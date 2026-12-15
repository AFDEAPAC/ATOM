# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Amazon Ergo (``ErgoForCausalLM``), text only, MXFP4 routed experts.

The reference is Hugging Face transformers' ``models/ergo/modeling_ergo.py``;
the arithmetic that needs no AITER is in ``ergo_math``. What sets the model
apart from the others here:

* the residual stream is float32: embeddings, every norm and every residual
  gate are, and each branch (attention, MLP) is computed in the model dtype;
* every sub-layer's output is RMS-normed (``post_*_layernorm``) before a learned
  gate adds it to the residual, so the TP all-reduce of a branch comes first;
* the experts are non-gated ReLU^2 MLPs, and each route's output is RMS-normed
  with its expert's own scale before the weighted sum. That norm is not linear,
  so no kernel can sum the routes first: the experts are split across the TP
  group whole (each rank holds 1/TP of them, with their whole intermediate
  width), every route is run as a row of its own, and the norm and the
  weighted sum come after, on routes that are complete;
* attention is GQA with a QK RMSNorm; every n-th layer has no position
  embedding and sees the whole context, the others a sliding window with
  interleaved RoPE.
"""

import contextlib
import functools
import json
import os

import torch
import torch.nn.functional as F
from aiter import ActivationType, QuantType, dtypes, topk_gating
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.fused_moe import fused_moe
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
from torch import nn

from atom.config import Config, get_current_atom_config
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from atom.model_ops.utils import atom_parameter
from atom.models.ergo_math import (
    ERGO_WEIGHTS_MAPPER,
    MXFP4_BLOCK,
    ErgoRotaryEmbedding,
    check_supported,
    combine_routes,
    is_dense_layer,
    is_global_layer,
    local_experts,
    relu2,
    residual_gate,
    rms_norm,
    sliding_window_size,
)
from atom.models.utils import IntermediateTensors, make_layers, maybe_prefix
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.decorators import support_torch_compile
from atom.utils.forward_context import pass_scheduled_tokens_gpu
from atom.utils.region_graph import token_graph

# Tokens whose routes one expert call holds: a route is a row of its own, so a
# long prefill's rows (and the float32 norm of them) are bounded by this.
ROUTED_TOKENS_PER_CALL = 4096


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(default)


class ErgoRMSNorm(nn.Module):
    """ErgoRMSNorm: a float32 weight, applied in float32."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = atom_parameter(torch.ones(size, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class ErgoResidualGate(nn.Module):
    """ErgoResidualGate: the learned per-channel mix of a branch and the residual."""

    def __init__(self, size: int):
        super().__init__()
        self.weight = atom_parameter(torch.zeros(size, dtype=torch.float32))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return residual_gate(branch, residual, self.weight)


class ErgoQKVParallelLinear(QKVParallelLinear):
    """The checkpoint's ``wqkv`` is one tensor, [q heads | k heads | v heads]."""

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        if loaded_shard_id is not None:
            return super().weight_loader(param, loaded_weight, loaded_shard_id)
        q_rows = self.total_num_heads * self.head_size
        kv_rows = self.total_num_kv_heads * self.head_size
        for shard_id, shard in zip(
            "qkv", loaded_weight.split([q_rows, kv_rows, kv_rows], dim=0)
        ):
            super().weight_loader(param, shard, shard_id)


class ErgoAttention(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        rotary: ErgoRotaryEmbedding,
        layer_idx: int,
        prefix: str,
    ):
        super().__init__()
        config = atom_config.hf_config
        self.head_dim = config.head_dim
        self.qkv_proj = ErgoQKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=None,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)
        is_global = is_global_layer(config, layer_idx)
        # A global layer has no position embedding; its logits take the
        # checkpoint's extra scale (the reference scales q and k by its root).
        self.rotary = None if is_global else rotary
        scale = self.head_dim**-0.5
        global_scale = getattr(config, "global_attention_scale", None)
        if is_global and global_scale is not None:
            scale *= global_scale
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale,
            num_kv_heads=self.num_kv_heads,
            kv_cache_dtype=atom_config.kv_cache_dtype,
            layer_num=layer_idx,
            per_layer_sliding_window=None if is_global else sliding_window_size(config),
            prefix=f"{prefix}.attn",
            rotary_emb=None,
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim))
        if self.rotary is not None:
            q, k = self.rotary(positions, q, k)
        out = self.attn(
            q.reshape(-1, self.q_size), k.reshape(-1, self.kv_size), v, positions
        )
        return self.o_proj(out)


def _transposed(linear: nn.Module) -> None:
    """The checkpoint stores this linear's weight as (in, out)."""
    load = linear.weight.weight_loader
    linear.weight.weight_loader = lambda param, loaded: load(param, loaded.t())


class ErgoMLP(nn.Module):
    """A ReLU^2 MLP: the dense layer's, or (``norm``) the shared expert, whose
    output is RMS-normed like a routed expert's."""

    def __init__(
        self,
        config,
        intermediate_size: int,
        prefix: str,
        stored_transposed: bool = False,
        norm: bool = False,
    ):
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            intermediate_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            reduce_results=True,
            prefix=f"{prefix}.down_proj",
        )
        if stored_transposed:
            _transposed(self.up_proj)
            _transposed(self.down_proj)
        self.norm = (
            ErgoRMSNorm(config.hidden_size, config.rms_norm_eps) if norm else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(relu2(self.up_proj(x)))
        return out if self.norm is None else self.norm(out)


class ErgoRouter(nn.Module):
    """ErgoTopkRouter: sigmoid scores, a selection-only bias, top-k, the picked
    scores renormalised and scaled. The logits are float32 from operands rounded
    to the model dtype."""

    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        self.weight = atom_parameter(
            torch.empty(config.num_experts, config.hidden_size, dtype=torch.float32)
        )
        self.weight.weight_loader = self._load_weight
        self.e_score_correction_bias = atom_parameter(
            torch.zeros(config.num_experts, dtype=torch.float32)
        )

    @staticmethod
    def _load_weight(param: nn.Parameter, loaded: torch.Tensor) -> None:
        # stored (hidden, experts); the reference rounds it to the model dtype
        param.data.copy_(loaded.t().to(torch.get_default_dtype()))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.weight)
        rows = x.shape[0]
        # rows topk_gating leaves alone (a graph bucket's pad rows) stay "no
        # expert": -1 ids, which fused_moe and combine_routes skip. Their
        # weights are left unwritten: combine_routes drops a route with no
        # expert whatever its weight holds.
        weights = torch.empty(rows, self.top_k, dtype=torch.float32, device=x.device)
        ids = torch.full((rows, self.top_k), -1, dtype=torch.int32, device=x.device)
        topk_gating(
            weights,
            ids,
            logits,
            self.e_score_correction_bias,
            True,
            self.routed_scaling_factor,
            score_func="sigmoid",
            num_valid_rows=pass_scheduled_tokens_gpu(rows),
        )
        return weights, ids


class ErgoExperts(nn.Module):
    """The routed experts: non-gated ReLU^2 MLPs with MXFP4 weights (one e8m0
    scale per 32 of the contraction dimension), run on bf16 activations by
    aiter's ``fused_moe`` (``Relu2``, ``per_1x32``, FP4 weights, gfx950).

    A rank holds experts [first, first + local) whole. The checkpoint stores a
    layer's experts as one uint8 stack per tensor, already in aiter's layout
    ([experts, n, k/2] packed E2M1, [experts, n, k/32] e8m0 scales); the loaders
    take a rank's slice of it and ``process_weights_after_loading`` shuffles.
    """

    def __init__(self, config, prefix: str = ""):
        super().__init__()
        tp = get_tp_group()
        self.num_experts = config.num_experts
        self.first, self.local = local_experts(
            self.num_experts, tp.rank_in_group, tp.world_size
        )
        # Topic 054: an optional per-layer expert placement (ERGO_EXPERT_PLACEMENT, a JSON file
        # {layer prefix: [[rank 0's experts], ...]}). Each rank holds its experts in ascending
        # global id order: CK's moe_sorting maps a global id to its local slot by a prefix sum
        # of the mask. Without the file the experts stay contiguous, as before.
        mine = list(range(self.first, self.first + self.local))
        path = os.environ.get("ERGO_EXPERT_PLACEMENT")
        if path:
            with open(path) as fh:
                table = json.load(fh)
            if prefix in table:
                mine = sorted(int(e) for e in table[prefix][tp.rank_in_group])
                if len(mine) != self.local or len(set(mine)) != self.local:
                    raise ValueError(f"{prefix}: placement needs {self.local} distinct experts a rank")
        self.mine_ids = mine
        self.hidden = config.hidden_size
        self.inter = config.moe_intermediate_size
        self.eps = config.rms_norm_eps
        # (n, k) of each projection: its output width, its contraction width
        self.shapes = {
            "up_proj": (self.inter, self.hidden),
            "down_proj": (self.hidden, self.inter),
        }
        for name, (n, k) in self.shapes.items():
            if k % 256:
                raise ValueError(
                    f"{name}: the CK-Tile MXFP4 kernels need k % 256 == 0, got {k}"
                )
            weight = atom_parameter(
                torch.empty(self.local, n, k // 2, dtype=dtypes.fp4x2)
            )
            scale = atom_parameter(
                torch.empty(self.local, n, k // MXFP4_BLOCK, dtype=torch.uint8)
            )
            weight.weight_loader = functools.partial(self._load_stack, name)
            scale.weight_loader = functools.partial(self._load_stack, f"{name}_scale")
            setattr(self, name, weight)
            setattr(self, f"{name}_scale", scale)
        self.output_norm_scale = atom_parameter(
            torch.ones(self.num_experts, self.hidden, dtype=torch.float32)
        )
        mask = torch.zeros(self.num_experts, dtype=torch.int32)
        mask[self.mine_ids] = 1
        self.register_buffer("expert_mask", mask, persistent=False)
        self.register_buffer("is_mine", mask.bool(), persistent=False)
        # fused_moe's per-row weight of a call's routes: one each, a view of this
        # instead of a fill kernel every call
        self.register_buffer(
            "route_ones",
            torch.ones(
                ROUTED_TOKENS_PER_CALL * config.num_experts_per_tok,
                1,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def _load_stack(self, name: str, param: nn.Parameter, loaded: torch.Tensor) -> None:
        want = (self.num_experts, *param.shape[1:])
        if tuple(loaded.shape) != want or loaded.element_size() != 1:
            raise ValueError(
                f"{name}: expected a byte stack of {want}, got "
                f"{tuple(loaded.shape)} {loaded.dtype}"
            )
        mine = loaded.index_select(0, torch.tensor(self.mine_ids, dtype=torch.long, device=loaded.device))
        param.data.view(torch.uint8).view(self.local, -1).copy_(
            mine.view(torch.uint8).reshape(self.local, -1)
        )

    def process_weights_after_loading(self) -> None:
        for name in self.shapes:
            weight = getattr(self, name)
            weight.data = moe_shuffle_weight(
                weight, experts_cnt=self.local, is_guinterleave=False, gate_up=False
            )
            weight.is_shuffled = True
            scale = getattr(self, f"{name}_scale")
            setattr(
                self,
                f"{name}_scale",
                atom_parameter(
                    moe_shuffle_scale(
                        scale.data.reshape(-1, scale.shape[-1]),
                        self.local,
                        is_guinterleave=False,
                        gate_up=False,
                    )
                ),
            )

    def route_outputs(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """x [n, hidden]; ids [n, top_k]. Each route's own expert output
        [n, top_k, hidden], raw: the rows of the routes whose expert is not this
        rank's hold whatever the kernel left."""
        n, top_k = ids.shape
        count = n * top_k
        ones = self.route_ones[:count]
        if ones.shape[0] != count:  # more tokens than one call's bound
            ones = torch.ones(count, 1, dtype=torch.float32, device=x.device)
        # one row a route, routed to its expert alone: aiter returns each
        # route's own output, which the norm in `combine` needs before any sum
        return fused_moe(
            x.repeat_interleave(top_k, dim=0),
            self.up_proj,
            self.down_proj,
            ones,
            ids.reshape(-1, 1),
            expert_mask=self.expert_mask,
            activation=ActivationType.Relu2,
            quant_type=QuantType.per_1x32,
            w1_scale=self.up_proj_scale,
            w2_scale=self.down_proj_scale,
        ).reshape(n, top_k, self.hidden)

    def combine(
        self, routes: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """This rank's experts' share of the layer's routed output [n, hidden],
        not yet summed over ranks, from `route_outputs`' routes and the
        router's weights and ids. Elementwise and reductions only: the compiled
        region runs it (see `combine_routes`)."""
        mine = self.is_mine[ids.clamp_min(0).long()] & (ids >= 0)
        return combine_routes(
            routes, mine, ids, self.output_norm_scale, weights, self.eps
        )

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """x [n, hidden]; weights, ids [n, top_k]. This rank's experts' share
        of the layer's routed output [n, hidden], not yet summed over ranks."""
        return self.combine(self.route_outputs(x, ids), weights, ids)


def ergo_routed_forward(
    hidden_states: torch.Tensor, layer_name: str, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return layer.routed_forward(hidden_states)


def ergo_routed_forward_fake(
    hidden_states: torch.Tensor, layer_name: str, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, hidden = hidden_states.shape
    return (
        hidden_states.new_empty(rows, top_k, hidden),
        hidden_states.new_empty(rows, top_k, dtype=torch.float32),
        hidden_states.new_empty(rows, top_k, dtype=torch.int32),
    )


ergo_routed_op = direct_register_custom_op(
    op_name="ergo_routed_forward",
    op_func=ergo_routed_forward,
    mutates_args=[],
    fake_impl=ergo_routed_forward_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


class ErgoMoE(nn.Module):
    """Routed experts plus the shared expert every token goes through."""

    def __init__(self, atom_config: Config, prefix: str):
        super().__init__()
        config = atom_config.hf_config
        self.layer_name = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        self.top_k = config.num_experts_per_tok
        self.gate = ErgoRouter(config)
        self.experts = ErgoExperts(config, prefix)
        self.shared_experts = ErgoMLP(
            config,
            config.shared_intermediate_size,
            f"{prefix}.shared_experts",
            stored_transposed=True,
            norm=True,
        )
        static_context = atom_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self
        # Topic 044 measurement only: routed tokens per expert, counted on the GPU
        # with no sync; rank 0 writes them when the trigger file names a new tag.
        self._count_on = os.environ.get("ERGO_EXPERT_COUNT_TRIGGER") is not None
        if self._count_on:
            self.register_buffer(
                "_expert_counts",
                torch.zeros(config.num_experts, dtype=torch.float32),
                persistent=False,
            )
            self._count_tag = None

    def routed_forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What the custom op runs: the router and the experts' MLPs, the parts
        that call kernels outside torch. Returns each route's raw output
        [n, top_k, hidden] with the router's weights and ids [n, top_k], which
        `forward` combines in the compiled region."""
        weights, ids = self.gate(x)
        if self._count_on:
            self._count(ids)
        n = x.shape[0]
        if n <= ROUTED_TOKENS_PER_CALL:
            return self.experts.route_outputs(x, ids), weights, ids
        routes = x.new_empty(n, self.top_k, x.shape[1])
        for start in range(0, n, ROUTED_TOKENS_PER_CALL):
            rows = slice(start, start + ROUTED_TOKENS_PER_CALL)
            routes[rows] = self.experts.route_outputs(x[rows], ids[rows])
        return routes, weights, ids

    def _count(self, ids: torch.Tensor) -> None:
        flat = ids.reshape(-1)
        self._expert_counts.scatter_add_(
            0, flat.long().clamp_min(0), (flat >= 0).to(torch.float32)
        )
        trigger = os.environ["ERGO_EXPERT_COUNT_TRIGGER"]
        try:
            with open(trigger) as fh:
                tag = fh.read().strip()
        except OSError:
            return
        if not tag or tag == self._count_tag:
            return
        self._count_tag = tag
        if get_tp_group().rank_in_group == 0:
            line = json.dumps(
                {"tag": tag, "layer": self.layer_name,
                 "counts": [int(c) for c in self._expert_counts.tolist()]}
            )
            with open(trigger + ".jsonl", "a") as fh:
                fh.write(line + chr(10))
        self._expert_counts.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        routes, weights, ids = ergo_routed_op(x, self.layer_name, self.top_k)
        routed = self.experts.combine(routes, weights, ids)
        if self.tp_size > 1:
            routed = tensor_model_parallel_all_reduce(routed)
        return routed + self.shared_experts(x)


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        rotary: ErgoRotaryEmbedding,
        layer_idx: int,
        prefix: str,
    ):
        super().__init__()
        config = atom_config.hf_config
        # the dtype the branches run in; the residual stream is float32
        self.branch_dtype = torch.get_default_dtype()
        self.self_attn = ErgoAttention(
            atom_config, rotary, layer_idx, f"{prefix}.self_attn"
        )
        if is_dense_layer(config, layer_idx):
            self.mlp = ErgoMLP(
                config, config.first_dense_intermediate_size, f"{prefix}.mlp"
            )
        else:
            self.mlp = ErgoMoE(atom_config, f"{prefix}.mlp")
        size, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = ErgoRMSNorm(size, eps)
        self.post_attention_layernorm = ErgoRMSNorm(size, eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(size, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(size, eps)
        self.attention_residual_gate = ErgoResidualGate(size)
        self.feedforward_residual_gate = ErgoResidualGate(size)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        residual = hidden_states
        branch = self.input_layernorm(residual).to(self.branch_dtype)
        branch = self.self_attn(positions, branch)
        branch = self.post_attention_layernorm(branch.float())
        residual = self.attention_residual_gate(branch, residual)

        branch = self.pre_feedforward_layernorm(residual).to(self.branch_dtype)
        branch = self.mlp(branch)
        branch = self.post_feedforward_layernorm(branch.float())
        return self.feedforward_residual_gate(branch, residual)


@token_graph
@support_torch_compile
class ErgoModel(nn.Module):
    def __init__(self, *, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = atom_config.hf_config
        if get_pp_group().world_size > 1:
            raise NotImplementedError("Ergo does not support pipeline parallelism")
        self.branch_dtype = torch.get_default_dtype()
        # The checkpoint's table and the reference's are float32 (1 GiB a rank
        # at TP8, twice a bf16 one); the lookup keeps it, as the stream is.
        with _default_dtype(torch.float32):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size
            )
        rotary = ErgoRotaryEmbedding(
            config.head_dim, atom_config.max_model_len, config.rope_theta
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: ErgoDecoderLayer(
                atom_config, rotary, layer_num, prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings(input_ids)
        hidden_states = inputs_embeds.float()
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states).to(self.branch_dtype)


class ErgoForCausalLM(nn.Module):
    hf_to_atom_mapper = ERGO_WEIGHTS_MAPPER
    # the shared expert is its own MLP with its own norm, not a slot of the
    # routed experts' stack
    disable_fused_shared_loading = True

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        self.atom_config = atom_config
        self.config = atom_config.hf_config
        check_supported(self.config)
        self.model = ErgoModel(
            atom_config=atom_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
