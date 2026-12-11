# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Amazon Ergo's checkpoint naming, config loading and pure arithmetic.

CPU-only. Each helper is checked against the formula of Hugging Face
transformers' ``models/ergo/modeling_ergo.py``, written out independently here.
"""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from atom.models.ergo_math import (
    ERGO_WEIGHTS_MAPPER,
    ErgoRotaryEmbedding,
    check_supported,
    combine_routes,
    expert_stack_is_k_major,
    experts_to_aiter_layout,
    is_dense_layer,
    is_global_layer,
    local_experts,
    relu2,
    residual_gate,
    rms_norm,
    route_reference,
    sliding_window_size,
)

ERGO_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "bos_token_id": 2,
    "eos_token_id": 1,
    "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 128,
    "hidden_size": 8192,
    "intermediate_size": 4096,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "model_flavor": "55b",
    "model_type": "ergo",
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 4096,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "quantization_config": {"quant_method": "mxfp4"},
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192,
    "source_tp_size": 1,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}

# every tensor name pattern of the checkpoint (N: layer index), with the layers
# that have it
CHECKPOINT_PATTERNS = {
    "layers.N.attention.k_norm.weight": "all",
    "layers.N.attention.q_norm.weight": "all",
    "layers.N.attention.wo.weight": "all",
    "layers.N.attention.wqkv.weight": "all",
    "layers.N.attention_norm.weight": "all",
    "layers.N.ffn_norm.weight": "all",
    "layers.N.post_attention_norm.weight": "all",
    "layers.N.post_attention_residual.scale": "all",
    "layers.N.post_ffn_norm.weight": "all",
    "layers.N.post_ffn_residual.scale": "all",
    "layers.N.feed_forward.down.weight": "dense",
    "layers.N.feed_forward.up.weight": "dense",
    "layers.N.feed_forward.down_proj": "moe",
    "layers.N.feed_forward.down_proj_scale": "moe",
    "layers.N.feed_forward.expert_output_norm.scale": "moe",
    "layers.N.feed_forward.gate_kernel": "moe",
    "layers.N.feed_forward.router_bias": "moe",
    "layers.N.feed_forward.shared_down_proj": "moe",
    "layers.N.feed_forward.shared_expert_output_norm.scale": "moe",
    "layers.N.feed_forward.shared_up_proj": "moe",
    "layers.N.feed_forward.up_proj": "moe",
    "layers.N.feed_forward.up_proj_scale": "moe",
    "norm.weight": "top",
    "output.weight": "top",
    "tok_embeddings.weight": "top",
}

# the model's parameter of each checkpoint pattern, layer N's (module paths of
# `atom/models/ergo.py`)
EXPECTED_NAMES = {
    "layers.N.attention.k_norm.weight": "model.layers.N.self_attn.k_norm.weight",
    "layers.N.attention.q_norm.weight": "model.layers.N.self_attn.q_norm.weight",
    "layers.N.attention.wo.weight": "model.layers.N.self_attn.o_proj.weight",
    "layers.N.attention.wqkv.weight": "model.layers.N.self_attn.qkv_proj.weight",
    "layers.N.attention_norm.weight": "model.layers.N.input_layernorm.weight",
    "layers.N.ffn_norm.weight": "model.layers.N.pre_feedforward_layernorm.weight",
    "layers.N.post_attention_norm.weight": "model.layers.N.post_attention_layernorm.weight",
    "layers.N.post_attention_residual.scale": "model.layers.N.attention_residual_gate.weight",
    "layers.N.post_ffn_norm.weight": "model.layers.N.post_feedforward_layernorm.weight",
    "layers.N.post_ffn_residual.scale": "model.layers.N.feedforward_residual_gate.weight",
    "layers.N.feed_forward.down.weight": "model.layers.N.mlp.down_proj.weight",
    "layers.N.feed_forward.up.weight": "model.layers.N.mlp.up_proj.weight",
    "layers.N.feed_forward.down_proj": "model.layers.N.mlp.experts.down_proj",
    "layers.N.feed_forward.down_proj_scale": "model.layers.N.mlp.experts.down_proj_scale",
    "layers.N.feed_forward.expert_output_norm.scale": "model.layers.N.mlp.experts.output_norm_scale",
    "layers.N.feed_forward.gate_kernel": "model.layers.N.mlp.gate.weight",
    "layers.N.feed_forward.router_bias": "model.layers.N.mlp.gate.e_score_correction_bias",
    "layers.N.feed_forward.shared_down_proj": "model.layers.N.mlp.shared_experts.down_proj.weight",
    "layers.N.feed_forward.shared_expert_output_norm.scale": "model.layers.N.mlp.shared_experts.norm.weight",
    "layers.N.feed_forward.shared_up_proj": "model.layers.N.mlp.shared_experts.up_proj.weight",
    "layers.N.feed_forward.up_proj": "model.layers.N.mlp.experts.up_proj",
    "layers.N.feed_forward.up_proj_scale": "model.layers.N.mlp.experts.up_proj_scale",
    "norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
    "tok_embeddings.weight": "model.embed_tokens.weight",
}


def config(**overrides):
    return SimpleNamespace(**{**ERGO_CONFIG, **overrides})


# ── checkpoint names ────────────────────────────────────────────────────────


def test_every_checkpoint_tensor_has_a_parameter():
    assert CHECKPOINT_PATTERNS.keys() == EXPECTED_NAMES.keys()
    for pattern, kind in CHECKPOINT_PATTERNS.items():
        layers = {"all": (0, 1, 63), "dense": (0,), "moe": (1, 63), "top": (None,)}
        for n in layers[kind]:
            name = pattern if n is None else pattern.replace("N", str(n))
            want = EXPECTED_NAMES[pattern]
            want = want if n is None else want.replace("N", str(n))
            assert ERGO_WEIGHTS_MAPPER._map_name(name) == want


def test_checkpoint_names_map_one_to_one():
    mapped = {
        ERGO_WEIGHTS_MAPPER._map_name(p.replace("N", "5")) for p in EXPECTED_NAMES
    }
    assert len(mapped) == len(EXPECTED_NAMES)


# ── config ──────────────────────────────────────────────────────────────────


def test_layer_plan():
    cfg = config()
    global_layers = [i for i in range(cfg.num_hidden_layers) if is_global_layer(cfg, i)]
    assert global_layers == list(range(3, 64, 4))
    assert [i for i in range(64) if is_dense_layer(cfg, i)] == [0]
    assert sliding_window_size(cfg) == 512
    assert sliding_window_size(SimpleNamespace(sliding_window=256)) == 256


def test_checkpoint_config_loads_as_a_plain_config(tmp_path):
    from atom.config import get_hf_config

    (tmp_path / "config.json").write_text(json.dumps(ERGO_CONFIG))
    hf_config = get_hf_config(str(tmp_path))
    assert hf_config.architectures == ["ErgoForCausalLM"]
    assert hf_config.model_type == "ergo"
    assert hf_config.rope_theta == 1e6
    assert sliding_window_size(hf_config) == 512
    assert is_global_layer(hf_config, 3) and not is_global_layer(hf_config, 4)
    check_supported(hf_config)


@pytest.mark.parametrize(
    "variant",
    [
        {"moe_expert_output_rms_norm": False},
        {"moe_latent_size": 1024},
        {"moe_routing_method": "softmax_topk"},
        {"tie_word_embeddings": True},
    ],
)
def test_unsupported_variants_are_refused(variant):
    with pytest.raises(ValueError):
        check_supported(config(**variant))


def test_architecture_is_registered():
    from atom.models.registry import support_model_arch_dict

    assert (
        support_model_arch_dict["ErgoForCausalLM"] == "atom.models.ergo.ErgoForCausalLM"
    )


def test_experts_split_whole_over_the_group():
    assert local_experts(256, 0, 8) == (0, 32)
    assert local_experts(256, 7, 8) == (224, 32)
    with pytest.raises(ValueError):
        local_experts(256, 0, 6)


# ── arithmetic ──────────────────────────────────────────────────────────────


def test_rms_norm_scales_in_float32_and_rounds_once():
    torch.manual_seed(0)
    x = torch.randn(3, 64).bfloat16()
    w = torch.randn(64) * 0.3 + 1
    out = rms_norm(x, w, 1e-12)
    xf = x.float()
    want = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-12) * w
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, want.bfloat16())
    assert rms_norm(xf, w, 1e-12).dtype == torch.float32


def test_relu2():
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0])
    torch.testing.assert_close(relu2(x), torch.tensor([0.0, 0.0, 0.0, 0.25, 9.0]))


def test_residual_gate_matches_the_reference_and_keeps_the_scale():
    torch.manual_seed(1)
    w = torch.randn(32)
    branch, residual = torch.randn(5, 32), torch.randn(5, 32)
    out = residual_gate(branch, residual, w)
    gate = torch.sigmoid(w)
    want = (
        gate * branch
        + torch.sqrt(1 + gate) * torch.exp(-0.5 * F.softplus(w)) * residual
    )
    torch.testing.assert_close(out, want)
    # the two coefficients are the cosine and sine of one angle
    one = residual_gate(torch.ones(1, 32), torch.zeros(1, 32), w)
    zero = residual_gate(torch.zeros(1, 32), torch.ones(1, 32), w)
    torch.testing.assert_close(one**2 + zero**2, torch.ones(1, 32))
    # a zero weight is the initial state: 1/2 of the branch, sqrt(3/4) of the residual
    init = residual_gate(torch.ones(1, 4), torch.ones(1, 4), torch.zeros(4))
    torch.testing.assert_close(init, torch.full((1, 4), 0.5 + 0.75**0.5))


def hf_rotate_half(x):
    return torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).flatten(-2)


def test_rope_is_interleaved_and_matches_the_reference():
    torch.manual_seed(2)
    head_dim, theta = 128, 1e6
    rope = ErgoRotaryEmbedding(head_dim, max_positions=4096, theta=theta)
    positions = torch.tensor([0, 1, 7, 511, 4095])
    q = torch.randn(5, 8, head_dim).bfloat16()
    k = torch.randn(5, 1, head_dim).bfloat16()
    q_out, k_out = rope(positions, q, k)

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim)
    )
    freqs = positions[:, None].double() * inv_freq.double()
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos, sin = emb.cos().float()[:, None, :], emb.sin().float()[:, None, :]
    for got, x in ((q_out, q), (k_out, k)):
        xf = x.float()
        want = (xf * cos + hf_rotate_half(xf) * sin).to(x.dtype)
        torch.testing.assert_close(got, want)
        assert got.dtype == x.dtype
    # position 0 is the identity
    torch.testing.assert_close(q_out[0], q[0])


def test_route_reference_picks_with_the_bias_and_weights_without_it():
    torch.manual_seed(3)
    logits = torch.randn(6, 32)
    bias = torch.zeros(32)
    bias[5] = 100.0  # in every token's top-k
    scale = 8**0.5
    weights, ids = route_reference(logits, bias, top_k=4, scale=scale)
    assert ids.shape == (6, 4) and (ids == 5).any(-1).all()
    scores = logits.sigmoid()
    for t in range(6):
        picked = scores[t, ids[t]]
        torch.testing.assert_close(weights[t], picked / picked.sum() * scale)
        assert set(ids[t].tolist()) == set((scores[t] + bias).topk(4).indices.tolist())
    torch.testing.assert_close(weights.sum(-1), torch.full((6,), scale))


def hf_experts(x, up, down, norm_scale, ids, weights, eps):
    """ErgoExperts.forward with its eager loop, on [n, hidden] activations."""
    n, top_k = ids.shape
    proj_out = x.new_zeros(n, top_k, x.shape[-1])
    for e in range(up.shape[0]):
        tok, pos = torch.where(ids == e)
        if tok.numel():
            h = relu2(x[tok] @ up[e])
            proj_out[tok, pos] = h @ down[e]
    flat = proj_out.view(n * top_k, -1)
    normalized = F.rms_norm(flat.float(), (flat.shape[-1],), eps=eps)
    flat = (normalized * norm_scale[ids.reshape(-1)]).to(x.dtype)
    out = (flat.view(n, top_k, -1) * weights.to(x.dtype).float().unsqueeze(-1)).sum(1)
    return out.to(x.dtype), proj_out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_combine_routes_matches_the_reference_experts(dtype):
    torch.manual_seed(4)
    n, top_k, experts, hidden, inter = 7, 3, 8, 16, 24
    x = torch.randn(n, hidden).to(dtype)
    up = (torch.randn(experts, hidden, inter) * 0.2).to(dtype)
    down = (torch.randn(experts, inter, hidden) * 0.2).to(dtype)
    norm_scale = torch.rand(experts, hidden) + 0.5
    ids = torch.stack([torch.randperm(experts)[:top_k] for _ in range(n)])
    weights = torch.rand(n, top_k)
    want, routes = hf_experts(x, up, down, norm_scale, ids, weights, 1e-12)

    everything = torch.ones(n, top_k, dtype=torch.bool)
    got = combine_routes(routes, everything, ids, norm_scale, weights, 1e-12)
    torch.testing.assert_close(got, want)


def test_combine_routes_sums_over_ranks_and_ignores_foreign_rows():
    torch.manual_seed(5)
    n, top_k, experts, hidden = 5, 4, 8, 16
    routes = torch.randn(n, top_k, hidden)
    norm_scale = torch.rand(experts, hidden) + 0.5
    ids = torch.stack([torch.randperm(experts)[:top_k] for _ in range(n)])
    weights = torch.rand(n, top_k)
    full = combine_routes(
        routes, torch.ones(n, top_k, dtype=torch.bool), ids, norm_scale, weights, 1e-12
    )
    partials = 0
    for first in (0, 4):  # two ranks with four experts each
        mine = (ids >= first) & (ids < first + 4)
        # what a rank holds for a route it did not run is whatever the kernel left
        garbage = torch.where(
            mine[..., None], routes, torch.full_like(routes, float("nan"))
        )
        partials = partials + combine_routes(
            garbage, mine, ids, norm_scale, weights, 1e-12
        )
    torch.testing.assert_close(partials, full)
    # a padding row (id -1) contributes nothing
    padded = ids.clone()
    padded[0] = -1
    nothing = combine_routes(routes, padded >= 0, padded, norm_scale, weights, 1e-12)
    assert torch.count_nonzero(nothing[0]) == 0


# ── MXFP4 expert layout ─────────────────────────────────────────────────────


def test_expert_stack_layouts():
    n, k = 4096, 8192  # up_proj: its packed payload is square
    assert expert_stack_is_k_major((n, k // 2), (n, k // 32), n, k) is False
    assert expert_stack_is_k_major((k // 2, n), (k // 32, n), n, k) is True
    n, k = 8192, 4096  # down_proj
    assert expert_stack_is_k_major((n, k // 2), (n, k // 32), n, k) is False
    assert expert_stack_is_k_major((k // 2, n), (k // 32, n), n, k) is True
    for payload, scale in (
        ((k, n // 2), (k // 32, n)),  # packed along n
        ((n, k // 2), (k // 32, n)),  # payload and scale disagree
        ((n, k // 4), (n, k // 32)),
    ):
        with pytest.raises(ValueError):
            expert_stack_is_k_major(payload, scale, n, k)


@pytest.mark.parametrize("n,k", [(64, 128), (128, 64)])
def test_either_storage_gives_aiters_layout(n, k):
    torch.manual_seed(6)
    experts = 3
    payload = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8)
    scale = torch.randint(100, 140, (experts, n, k // 32), dtype=torch.uint8)

    same = experts_to_aiter_layout(payload, scale, n, k, k_major=False)
    k_major = experts_to_aiter_layout(
        payload.transpose(1, 2).contiguous(),
        scale.transpose(1, 2).contiguous(),
        n,
        k,
        k_major=True,
    )
    for got in (same, k_major):
        assert got[0].shape == (experts, n, k // 2) and got[0].is_contiguous()
        assert got[1].shape == (experts, n, k // 32) and got[1].is_contiguous()
        torch.testing.assert_close(got[0], payload)
        torch.testing.assert_close(got[1], scale)
