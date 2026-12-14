# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's routed-experts host code, CPU only, run by ``test_ergo_experts_host.py``
in a subprocess (it installs stand-ins for AITER in ``sys.modules``).

The REAL ``ErgoRouter``, ``ErgoExperts`` (its loaders and
``process_weights_after_loading``) and ``ErgoMoE.routed_forward`` over a small
layer split across two TP ranks, against transformers' ``ErgoExperts`` with its
eager loop on the same MXFP4 weights dequantized, the stacks fed as the
checkpoint stores them ([experts, n, k/2] and [experts, n, k/32] bytes).

Then the loaders again at the checkpoint's real sizes and dtypes (the
safetensors headers), on the meta device: every tensor of a MoE layer is fed to
the module that takes it, and its parameter must come out the shape and dtype
the model computes with.

AITER's ``fused_moe`` and shuffles are stand-ins: the shuffles are the identity
and ``fused_moe`` dequantizes the weights it is handed and runs each row on its
one expert. It cannot say whether the kernels, their layout or the nibble order
of the checkpoint are right: that needs a GPU.
"""

import enum
import sys
import types
from types import SimpleNamespace

import torch
import torch.nn.functional as F

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dequantize(payload: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[experts, n, k/2] packed E2M1 (element 2i in the low nibble) and
    [experts, n, k/32] e8m0 scales -> float [experts, n, k]."""
    codes = torch.stack((payload & 0xF, payload >> 4), -1).flatten(-2)
    lut = torch.tensor(E2M1 + [-v for v in E2M1])
    scales = torch.pow(2.0, scale.float() - 127).repeat_interleave(32, -1)
    return lut[codes.long()] * scales


def quantize(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float [experts, k, n] -> MXFP4 payload [experts, n, k/2] and e8m0 scales
    [experts, n, k/32], one scale per 32 of k."""
    wt = w_kn.transpose(1, 2).contiguous()
    e, n, k = wt.shape
    blocks = wt.view(e, n, k // 32, 32)
    exp = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-30) / 6.0))
    scaled = blocks / torch.pow(2.0, exp)[..., None]
    mag = (scaled.abs()[..., None] - torch.tensor(E2M1)).abs().argmin(-1)
    code = (mag + 8 * (scaled < 0)).to(torch.uint8).view(e, n, k)
    payload = (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()
    return payload, (exp + 127).clamp(0, 254).to(torch.uint8)


def install_stand_ins() -> SimpleNamespace:
    """``aiter`` and the atom modules that need the GPU stack, as stand-ins."""

    class ActivationType(enum.Enum):
        Relu2 = 5

    class QuantType(enum.Enum):
        per_1x32 = 4

    group = SimpleNamespace(rank_in_group=0, world_size=1)

    def add(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module

    def topk_gating(weights, ids, logits, bias, renormalize, scale, **kwargs):
        # aiter's: sigmoid scores, the bias picks, the picked scores renormalised
        scores = logits.sigmoid()
        picked = (scores + bias).topk(ids.shape[1], sorted=False).indices
        chosen = scores.gather(1, picked)
        weights.copy_(chosen / chosen.sum(-1, keepdim=True) * scale)
        ids.copy_(picked.to(torch.int32))

    def fused_moe(
        x,
        w1,
        w2,
        topk_w,
        topk_ids,
        expert_mask,
        activation,
        quant_type,
        w1_scale,
        w2_scale,
    ):
        assert activation == ActivationType.Relu2 and quant_type == QuantType.per_1x32
        assert w1.is_shuffled and w2.is_shuffled
        local = w1.shape[0]
        up = dequantize(
            w1.data.view(torch.uint8), w1_scale.data.view(local, -1, w1_scale.shape[-1])
        )
        down = dequantize(
            w2.data.view(torch.uint8), w2_scale.data.view(local, -1, w2_scale.shape[-1])
        )
        index = torch.cumsum(expert_mask, 0) - 1  # global id -> this rank's
        out = torch.zeros(x.shape[0], down.shape[1])
        for row in range(x.shape[0]):
            expert = int(topk_ids[row, 0])
            if expert < 0 or not expert_mask[expert]:
                continue  # the rows a rank does not run are left as they are
            e = int(index[expert])
            hidden = F.relu(up[e] @ x[row].float()).square()
            out[row] = (down[e] @ hidden) * topk_w[row, 0]
        return out.to(x.dtype)

    class Linear:
        """What the model's linears are to the loaders under test."""

    add(
        "aiter",
        ActivationType=ActivationType,
        QuantType=QuantType,
        dtypes=SimpleNamespace(fp4x2=torch.float4_e2m1fn_x2),
        topk_gating=topk_gating,
    )
    add("aiter.dist")
    add("aiter.dist.communication_op", tensor_model_parallel_all_reduce=lambda x: x)
    add(
        "aiter.dist.parallel_state",
        get_pp_group=lambda: SimpleNamespace(world_size=1),
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tp_group=lambda: group,
    )
    add("aiter.fused_moe", fused_moe=fused_moe)
    add("aiter.ops")
    add(
        "aiter.ops.shuffle",
        moe_shuffle_weight=lambda w, **kwargs: w.data.clone(),
        moe_shuffle_scale=lambda s, experts, **kwargs: s.clone(),
    )
    add("atom.model_ops.base_attention", Attention=object)
    add(
        "atom.model_ops.embed_head",
        ParallelLMHead=object,
        VocabParallelEmbedding=object,
    )
    add(
        "atom.model_ops.linear",
        ColumnParallelLinear=object,
        QKVParallelLinear=Linear,
        RowParallelLinear=object,
    )
    add(
        "atom.model_ops.utils",
        atom_parameter=lambda t: torch.nn.Parameter(t, requires_grad=False),
    )
    return group


def reference_moe(cfg, x, gate_kernel, bias, up, down, norm_scale):
    """The transformers layer's routed part on [experts, in, out] float
    weights: ErgoTopkRouter, then ErgoExperts' loop and its tail."""
    from atom.models.ergo_math import relu2, route_reference

    logits = F.linear(x.float(), gate_kernel.t())
    weights, ids = route_reference(
        logits, bias, cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor
    )
    n, top_k = ids.shape
    proj = torch.zeros(n, top_k, x.shape[-1])
    for e in range(up.shape[0]):
        tok, pos = torch.where(ids == e)
        if tok.numel():
            proj[tok, pos] = relu2(x[tok] @ up[e]) @ down[e]
    flat = proj.view(n * top_k, -1)
    normed = F.rms_norm(flat, (flat.shape[-1],), eps=cfg.rms_norm_eps)
    normed = normed * norm_scale[ids.reshape(-1)]
    return (normed.view(n, top_k, -1) * weights.unsqueeze(-1)).sum(1), ids


def legacy_routed_forward(ergo, layer, x):
    """``ErgoMoE.routed_forward`` before the combine moved out of the custom op,
    written out as it was: the router, then per chunk the experts' MLPs and the
    route combine, all in the op (a mask by multiply, ``torch.zeros`` weights)."""
    from atom.models.ergo_math import combine_routes

    experts = layer.experts
    weights, ids = layer.gate(x)
    weights = torch.nan_to_num(weights)  # the old router zero-filled
    out = torch.empty_like(x)
    for start in range(0, x.shape[0], ergo.ROUTED_TOKENS_PER_CALL):
        rows = slice(start, start + ergo.ROUTED_TOKENS_PER_CALL)
        n, top_k = ids[rows].shape
        routes = ergo.fused_moe(
            x[rows].repeat_interleave(top_k, dim=0),
            experts.up_proj,
            experts.down_proj,
            torch.ones(n * top_k, 1, dtype=torch.float32, device=x.device),
            ids[rows].reshape(-1, 1),
            expert_mask=experts.expert_mask,
            activation=ergo.ActivationType.Relu2,
            quant_type=ergo.QuantType.per_1x32,
            w1_scale=experts.up_proj_scale,
            w2_scale=experts.down_proj_scale,
        ).reshape(n, top_k, experts.hidden)
        mine = (ids[rows] >= experts.first) & (
            ids[rows] < experts.first + experts.local
        )
        out[rows] = combine_routes(
            routes,
            mine,
            ids[rows],
            experts.output_norm_scale,
            weights[rows],
            experts.eps,
        )
    return out


def check_checkpoint_sizes(ergo, group) -> None:
    """The loaders at the real model's sizes, TP8 rank 5, on the meta device
    (nothing is allocated), fed the safetensors headers' tensors of layer N."""
    cfg = SimpleNamespace(
        num_experts=256,
        hidden_size=8192,
        moe_intermediate_size=4096,
        rms_norm_eps=1e-12,
        num_experts_per_tok=8,
        moe_routed_scaling_factor=8**0.5,
    )
    group.rank_in_group, group.world_size = 5, 8
    bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    previous = torch.get_default_dtype()
    torch.set_default_dtype(bf16)  # the dtype the engine builds the model in
    try:
        with torch.device("meta"):
            experts, router = ergo.ErgoExperts(cfg), ergo.ErgoRouter(cfg)
            header = {
                "up_proj": (256, 4096, 4096),
                "up_proj_scale": (256, 4096, 256),
                "down_proj": (256, 8192, 2048),
                "down_proj_scale": (256, 8192, 128),
            }
            for name, shape in header.items():
                param = getattr(experts, name)
                param.weight_loader(param, torch.empty(shape, dtype=u8))
            experts.output_norm_scale.data.copy_(torch.empty(256, 8192, dtype=f32))
            router.weight.weight_loader(  # stored (hidden, experts)
                router.weight, torch.empty(8192, 256, dtype=bf16)
            )
            router.e_score_correction_bias.data.copy_(torch.empty(256, dtype=f32))
            experts.process_weights_after_loading()
            # this rank's 32 experts, in aiter's layout
            assert experts.up_proj.shape == (32, 4096, 4096)
            assert experts.down_proj.shape == (32, 8192, 2048)
            assert experts.up_proj_scale.shape == (32 * 4096, 256)
            assert experts.down_proj_scale.shape == (32 * 8192, 128)
            assert experts.up_proj_scale.dtype == u8
            assert experts.output_norm_scale.dtype == f32
            assert router.weight.shape == (256, 8192) and router.weight.dtype == f32
            assert router.e_score_correction_bias.dtype == f32

            # wqkv [10240, 8192] is one [q | k | v] tensor
            loads = []

            class Probe(ergo.ErgoQKVParallelLinear):
                def __init__(self):
                    self.total_num_heads, self.total_num_kv_heads = 64, 8
                    self.head_size = 128

            def record(self, param, loaded, shard_id=None):
                loads.append((shard_id, tuple(loaded.shape)))

            ergo.ErgoQKVParallelLinear.__mro__[1].weight_loader = record
            Probe().weight_loader(None, torch.empty(10240, 8192, dtype=bf16))
            assert loads == [
                ("q", (8192, 8192)),
                ("k", (1024, 8192)),
                ("v", (1024, 8192)),
            ], loads

            # the shared expert's (in, out) tensors reach the linear as (out, in)
            seen = []
            linear = SimpleNamespace(
                weight=SimpleNamespace(
                    weight_loader=lambda p, w: seen.append(w.stride())
                )
            )
            ergo._transposed(linear)
            linear.weight.weight_loader(None, torch.empty(8192, 8192, dtype=bf16))
            assert seen == [(1, 8192)], seen  # a transposed view of the stored one
    finally:
        torch.set_default_dtype(previous)


def main() -> None:
    group = install_stand_ins()
    from atom.models import ergo

    torch.manual_seed(0)
    experts_n, hidden, inter, top_k, ranks = 8, 256, 256, 2, 2
    cfg = SimpleNamespace(
        num_experts=experts_n,
        hidden_size=hidden,
        moe_intermediate_size=inter,
        rms_norm_eps=1e-12,
        num_experts_per_tok=top_k,
        moe_routed_scaling_factor=8**0.5,
    )
    up_payload, up_scale = quantize(torch.randn(experts_n, hidden, inter) * 0.05)
    down_payload, down_scale = quantize(torch.randn(experts_n, inter, hidden) * 0.05)
    up = dequantize(up_payload, up_scale).transpose(1, 2)  # [experts, in, out]
    down = dequantize(down_payload, down_scale).transpose(1, 2)
    norm_scale = torch.rand(experts_n, hidden) + 0.5
    gate_kernel = torch.randn(hidden, experts_n) * 0.1  # stored (hidden, experts)
    bias = torch.randn(experts_n) * 0.1
    x = torch.randn(11, hidden)
    want, ids = reference_moe(cfg, x, gate_kernel, bias, up, down, norm_scale)
    assert set(ids.flatten().tolist()) == set(range(experts_n)), "every expert is used"

    ergo.pass_scheduled_tokens_gpu = lambda rows: None
    for chunk in (4096, 4):  # the whole batch, and in pieces of 4 tokens
        ergo.ROUTED_TOKENS_PER_CALL = chunk
        total = 0
        for rank in range(ranks):
            group.rank_in_group, group.world_size = rank, ranks
            experts, router = ergo.ErgoExperts(cfg), ergo.ErgoRouter(cfg)
            stacks = {
                "up_proj": up_payload,
                "up_proj_scale": up_scale,
                "down_proj": down_payload,
                "down_proj_scale": down_scale,
            }
            for name, stack in stacks.items():
                param = getattr(experts, name)
                param.weight_loader(param, stack)  # uint8, as safetensors gives
            experts.output_norm_scale.data.copy_(norm_scale)
            router.weight.weight_loader(router.weight, gate_kernel)
            router.e_score_correction_bias.data.copy_(bias)
            experts.process_weights_after_loading()
            assert experts.up_proj.is_shuffled and experts.down_proj.is_shuffled
            layer = SimpleNamespace(gate=router, experts=experts, top_k=top_k)
            # what the custom op returns, and what the compiled region does
            # with it, against the combine the op used to hold
            routes, weights, ids = ergo.ErgoMoE.routed_forward(layer, x)
            assert routes.shape == (x.shape[0], top_k, hidden)
            assert ids.dtype == torch.int32 and weights.dtype == torch.float32
            share = experts.combine(routes, weights, ids)
            old = legacy_routed_forward(ergo, layer, x)
            torch.testing.assert_close(share, old, rtol=1e-6, atol=1e-6)
            total = total + share
        error = (total - want).abs().max().item()
        assert error < 1e-4, (chunk, error)

    # rows topk_gating does not write (a graph bucket's pad rows) stay "no expert"
    real_gating, ergo.topk_gating = ergo.topk_gating, lambda *args, **kwargs: None
    try:
        weights, ids = router(x)
    finally:
        ergo.topk_gating = real_gating
    assert (ids == -1).all()  # the weights of such rows are unwritten
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32

    # pad rows (topk_gating leaves them alone: ids -1, weights whatever memory
    # held, NaN here) contribute nothing, and the rows before them are as
    # without the padding
    group.rank_in_group, group.world_size = 0, ranks
    experts, router = ergo.ErgoExperts(cfg), ergo.ErgoRouter(cfg)
    for name, stack in {
        "up_proj": up_payload,
        "up_proj_scale": up_scale,
        "down_proj": down_payload,
        "down_proj_scale": down_scale,
    }.items():
        param = getattr(experts, name)
        param.weight_loader(param, stack)
    experts.output_norm_scale.data.copy_(norm_scale)
    router.weight.weight_loader(router.weight, gate_kernel)
    router.e_score_correction_bias.data.copy_(bias)
    experts.process_weights_after_loading()
    layer = SimpleNamespace(gate=router, experts=experts, top_k=top_k)
    valid_rows = 7
    full_routes, full_weights, full_ids = ergo.ErgoMoE.routed_forward(layer, x)
    full = experts.combine(full_routes, full_weights, full_ids)
    real_gating = ergo.topk_gating

    def gate_valid_rows_only(weights, ids, logits, *args, **kwargs):
        real_gating(weights[:valid_rows], ids[:valid_rows], logits[:valid_rows], *args)
        weights[valid_rows:] = float("nan")

    ergo.topk_gating = gate_valid_rows_only
    try:
        routes, weights, ids = ergo.ErgoMoE.routed_forward(layer, x)
    finally:
        ergo.topk_gating = real_gating
    assert (ids[valid_rows:] == -1).all()
    padded = experts.combine(routes, weights, ids)
    assert torch.isfinite(padded).all()
    assert torch.count_nonzero(padded[valid_rows:]) == 0
    torch.testing.assert_close(padded[:valid_rows], full[:valid_rows])

    # the custom op: one schema returning the routes, the weights and the ids,
    # its fake implementation of the same shapes and dtypes
    schema = torch.ops.aiter.ergo_routed_forward.default._schema
    assert len(schema.returns) == 3, schema
    fake = ergo.ergo_routed_forward_fake(x.to(torch.bfloat16), "layer", top_k)
    assert [(t.shape, t.dtype) for t in fake] == [
        (torch.Size([11, top_k, hidden]), torch.bfloat16),
        (torch.Size([11, top_k]), torch.float32),
        (torch.Size([11, top_k]), torch.int32),
    ]

    # a stack that is not the layout aiter takes is refused, not reinterpreted
    group.rank_in_group, group.world_size = 0, ranks
    experts = ergo.ErgoExperts(cfg)
    for bad in (
        up_payload.transpose(1, 2).contiguous(),  # [experts, k/2, n]
        up_payload.to(torch.int32),  # not bytes
    ):
        try:
            experts.up_proj.weight_loader(experts.up_proj, bad)
        except ValueError:
            continue
        raise AssertionError("a stack of the wrong layout was taken")

    check_checkpoint_sizes(ergo, group)
    print("ok")


if __name__ == "__main__":
    main()
