# SPDX-License-Identifier: MIT
"""Opt-in gfx942 BF16 two-source attention with inverse RoPE."""

import logging
from functools import cache

from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src

logger = logging.getLogger("atom")


@cache
def hip_csa_kernel():
    if get_gfx_runtime() != "gfx942":
        return None
    try:
        from aiter.ops.sparse_attn_v4_gfx942 import sparse_attn_v4_gfx942
    except ImportError:
        logger.warning(
            "ATOM_DSV41_HIP_CSA requires AITER sparse_attn_v4_gfx942; using standard attention"
        )
        return None
    return sparse_attn_v4_gfx942


@cache
def _log_dispatch(decode, fallback):
    logger.info(
        "V4.1 BF16 CSA %s: %s",
        "Decode" if decode else "Prefill",
        "standard attention + inverse RoPE (unsupported input layout)"
        if fallback
        else "AITER HIP with inverse RoPE",
    )


def hip_csa_with_inverse_rope(q, *kv_and_sink, rope, positions, decode):
    """Both paths return inverse-rotated BF16 so projection can consume them directly."""
    positions = positions.flatten()
    try:
        result = hip_csa_kernel()(
            q,
            *kv_and_sink,
            cos=rope.cos_cache,
            sin=rope.sin_cache,
            positions=positions,
            decode=decode,
        )
    except ValueError:
        # AITER rejects unsupported layouts before the launch. HIP launch errors propagate.
        _log_dispatch(decode, True)
        result = sparse_attn_v4_paged_2src(
            q, *kv_and_sink, out=q if q.is_contiguous() else None
        )
        return rope(result.unsqueeze(0), positions, inverse=True).squeeze(0)
    _log_dispatch(decode, False)
    return result
