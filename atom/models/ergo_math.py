# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Amazon Ergo's pure arithmetic and checkpoint naming, apart from ``ergo`` so
that it imports without AITER and the CPU tests can run it.

The reference is Hugging Face transformers' ``models/ergo`` (``modeling_ergo.py``,
``configuration_ergo.py`` and its checkpoint renames in ``conversion_mapping.py``).
Each function says which of its ops it mirrors.
"""

import torch
import torch.nn.functional as F
from torch import nn

from atom.model_loader.weight_names import WeightsMapper

MXFP4_BLOCK = 32

# The checkpoint is the training framework's serving export; transformers
# renames it with `conversion_mapping.py`'s "ergo" list. These are the same
# renames onto this port's module names. The router and the shared expert are
# stored transposed: their loaders (`ergo.py`) transpose, a name map cannot.
ERGO_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "tok_embeddings.": "model.embed_tokens.",
        "norm.": "model.norm.",
        "output.": "lm_head.",
        "layers.": "model.layers.",
    },
    orig_to_new_substr={
        ".attention_norm.": ".input_layernorm.",
        ".post_attention_norm.": ".post_attention_layernorm.",
        ".ffn_norm.": ".pre_feedforward_layernorm.",
        ".post_ffn_norm.": ".post_feedforward_layernorm.",
        ".post_attention_residual.scale": ".attention_residual_gate.weight",
        ".post_ffn_residual.scale": ".feedforward_residual_gate.weight",
        ".attention.wqkv.": ".self_attn.qkv_proj.",
        ".attention.wo.": ".self_attn.o_proj.",
        ".attention.q_norm.": ".self_attn.q_norm.",
        ".attention.k_norm.": ".self_attn.k_norm.",
        # the leading dense layers' MLP
        ".feed_forward.up.": ".mlp.up_proj.",
        ".feed_forward.down.": ".mlp.down_proj.",
        # the MoE layers: router, routed experts (up_proj / down_proj and
        # their *_scale), shared expert
        ".feed_forward.gate_kernel": ".mlp.gate.weight",
        ".feed_forward.router_bias": ".mlp.gate.e_score_correction_bias",
        ".feed_forward.up_proj": ".mlp.experts.up_proj",
        ".feed_forward.down_proj": ".mlp.experts.down_proj",
        ".feed_forward.expert_output_norm.scale": ".mlp.experts.output_norm_scale",
        ".feed_forward.shared_up_proj": ".mlp.shared_experts.up_proj.weight",
        ".feed_forward.shared_down_proj": ".mlp.shared_experts.down_proj.weight",
        ".feed_forward.shared_expert_output_norm.scale": ".mlp.shared_experts.norm.weight",
    },
)


def is_global_layer(config, layer_idx: int) -> bool:
    """Every n-th layer attends to the whole context and has no position
    embedding; the others slide (``ErgoConfig.__post_init__``'s layer_types)."""
    return (layer_idx + 1) % config.global_attention_every_n_layers == 0


def is_dense_layer(config, layer_idx: int) -> bool:
    return layer_idx < config.num_dense_blocks


def sliding_window_size(config) -> int:
    """Checkpoints call it ``local_attention_window`` (ErgoConfig.attribute_map)."""
    window = getattr(config, "local_attention_window", None)
    return window if window is not None else config.sliding_window


def check_supported(config) -> None:
    """Refuse the config variants transformers' Ergo has no code for, instead of
    running them as the default."""
    if not getattr(config, "moe_expert_output_rms_norm", True):
        raise ValueError("Ergo without the per-expert output RMSNorm is not supported")
    if getattr(config, "moe_latent_size", 0):
        raise ValueError("Ergo with a latent MoE (moe_latent_size) is not supported")
    if getattr(config, "moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
        raise ValueError(f"unsupported Ergo routing {config.moe_routing_method!r}")
    if getattr(config, "tie_word_embeddings", False):
        raise ValueError("Ergo has an untied output head")


def local_experts(num_experts: int, rank: int, world: int) -> tuple[int, int]:
    """(first expert, count) of the experts a TP rank holds: the experts are
    split across the group, each whole, because the per-route output RMSNorm
    needs every route's complete output."""
    if num_experts % world:
        raise ValueError(f"{num_experts} experts do not split over {world} ranks")
    count = num_experts // world
    return rank * count, count


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """ErgoRMSNorm: normalised and scaled in float32 (the weight is not 1 + w),
    rounded once to the input's dtype."""
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """ACT2FN["relu2"]."""
    return F.relu(x).square()


def residual_gate(
    branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """ErgoResidualGate: ``sigmoid(w) * branch + sqrt(1 + sigmoid(w)) *
    exp(-softplus(w) / 2) * residual``, all in float32. The two coefficients'
    squares sum to one."""
    w = weight.float()
    branch_gate = torch.sigmoid(w)
    residual_gate_ = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(w))
    return branch_gate * branch + residual_gate_ * residual


class ErgoRotaryEmbedding(nn.Module):
    """ErgoRotaryEmbedding for the sliding layers (the global ones have none).

    Interleaved pairs (x[2i], x[2i+1]), not the half split of Llama. The angles
    are formed in float64 from a float32 ``inv_freq`` and rounded to float32,
    as the reference does, so a position of 1e6 keeps its phase.
    """

    def __init__(self, head_dim: int, max_positions: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim)
        )
        angles = torch.arange(max_positions, dtype=torch.double)[:, None] * (
            inv_freq.double()[None, :]
        )
        self.register_buffer("cos_cache", angles.cos().float(), persistent=False)
        self.register_buffer("sin_cache", angles.sin().float(), persistent=False)

    def forward(
        self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: [tokens, heads, head_dim]; rotated in float32, rounded back."""
        cos = self.cos_cache[positions][:, None, :]
        sin = self.sin_cache[positions][:, None, :]
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        even, odd = xf[..., 0::2], xf[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


def route_reference(
    logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """ErgoTopkRouter after its linear: sigmoid scores, the bias picks the
    experts but does not weight them, the picked scores renormalised and scaled,
    the weights rounded to the hidden dtype. ``logits`` float32 [n, experts].
    The port routes with aiter's ``topk_gating``; this is what it is checked
    against."""
    scores = logits.sigmoid()
    ids = (scores + bias).topk(top_k, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * scale
    return weights, ids


def combine_routes(
    routes: torch.Tensor,
    valid: torch.Tensor,
    expert_ids: torch.Tensor,
    norm_scale: torch.Tensor,
    weights: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """ErgoExperts' tail: each route's output RMS-normed with its expert's
    learned scale, then the weighted sum over the routes.

    routes [n, k, hidden] (the expert MLPs' outputs); valid [n, k] bool, the
    routes whose expert this rank ran (an invalid route contributes nothing,
    whatever its row holds); expert_ids [n, k] global ids; norm_scale
    [experts, hidden] float32; weights [n, k] float32. Returns [n, hidden] in
    the routes' dtype: each normed route rounded to it, the sum in float32.
    """
    dtype = routes.dtype
    routes = torch.where(valid[..., None], routes, torch.zeros((), dtype=dtype))
    ids = expert_ids.long().clamp(0, norm_scale.shape[0] - 1)
    normed = F.rms_norm(routes.float(), (routes.shape[-1],), None, eps)
    normed = (normed * norm_scale[ids]).to(dtype)
    weights = weights.to(dtype).float() * valid
    return (normed.float() * weights[..., None]).sum(1).to(dtype)


def expert_stack_is_k_major(
    payload_shape: tuple[int, ...], scale_shape: tuple[int, ...], n: int, k: int
) -> bool:
    """Whether a checkpoint's MXFP4 expert stack is stored [k, n] (the layout of
    transformers' bf16 ``up_proj`` [experts, in, out]) rather than [n, k], from
    the shapes after the expert axis. The scale decides: the packed payload of
    the up projection is square. Raises on any other layout."""
    if payload_shape == (n, k // 2) and scale_shape == (n, k // MXFP4_BLOCK):
        return False
    if payload_shape == (k // 2, n) and scale_shape == (k // MXFP4_BLOCK, n):
        return True
    raise ValueError(
        f"MXFP4 expert stack of payload {payload_shape} and scale {scale_shape}: "
        f"expected [n, k/2] / [n, k/32] or [k/2, n] / [k/32, n] for n={n}, k={k} "
        "(packed along k, one e8m0 scale per 32 of k)"
    )


def experts_to_aiter_layout(
    payload: torch.Tensor, scale: torch.Tensor, n: int, k: int, k_major: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """A stack's payload bytes [experts, ...] and e8m0 scales [experts, ...] as
    aiter's ``fused_moe`` takes them before its shuffle: [experts, n, k/2] and
    [experts, n, k/32]. ``k_major`` from `expert_stack_is_k_major`."""
    experts = payload.shape[0]
    if k_major:
        payload = payload.reshape(experts, k // 2, n).transpose(1, 2)
        scale = scale.reshape(experts, k // MXFP4_BLOCK, n).transpose(1, 2)
    else:
        payload = payload.reshape(experts, n, k // 2)
        scale = scale.reshape(experts, n, k // MXFP4_BLOCK)
    return payload.contiguous(), scale.contiguous()
