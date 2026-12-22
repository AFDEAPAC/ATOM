# SPDX-License-Identifier: MIT
"""Load-time FP4PTPC conversion of a native DeepSeek-V4.1 checkpoint (fix8).

The published FP4PTPC checkpoint stores the dense linears the conversion covers
(`layers.converted_linear_spec`) as per-channel FP8: the weight is the native
FP8 weight dequantized with its 32x32 e8m0 block scale and stored again with one
F32 scale per output row, `2 ** ceil(log2(rowmax / 448))`. That scale is a power
of two, so the re-scaling loses nothing but the subnormal range of the FP8 grid.
This module does the same to the tensors of a native checkpoint as they are read
(`fp4ptpc_online`), so everything after the reader (parameters, TP slicing,
shared-expert fusion) is the FP4PTPC path unchanged.

`convert_linear(weight, scale)` converts one linear; `requant_weights(weights,
expected)` wraps a weight iterator, converts the eligible linears in it, counts
them and asserts the count against `expected`.
"""

import logging
import re
import time

import torch

logger = logging.getLogger("atom")

BLOCK = 32
FP8_MAX = 448.0

# The linears of `layers.converted_linear_spec`, named as the checkpoint names them.
# The draft (`mtp.`), the Engram tables (`.engram.embed.`) and `.wo_a` stay native.
_ELIGIBLE = re.compile(
    r"^layers\.\d+\."
    r"(?:attn\.(?:wq_a|wq_b|wkv|wo_b|indexer\.wq_b)"
    r"|engram\.wkv"
    r"|ffn\.shared_experts\.(?:w1|w2|w3))"
    r"\.(?P<kind>weight|scale)$"
)


def is_eligible(name: str) -> str | None:
    """"weight" or "scale" for a tensor of an eligible linear, else None."""
    match = _ELIGIBLE.match(name)
    return match.group("kind") if match else None


def convert_linear(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(FP8 [N, K] weight, e8m0 [ceil(N/32), ceil(K/32)] block scale) ->
    (FP8 [N, K] weight, F32 [N, 1] per-row scale).

    A non-finite weight or block scale raises: the published conversion has none
    (checked on all 290 tensors of the 1017 checkpoint), and a NaN here would only
    move into a row scale. An all-zero row has no scale to derive; it gets 1.0 and
    stays zero (the published checkpoint has no such row either)."""
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu:
        raise ValueError(
            f"native linear expected (float8_e4m3fn, float8_e8m0fnu), got "
            f"({weight.dtype}, {scale.dtype})"
        )
    n, k = weight.shape
    if tuple(scale.shape) != ((n + BLOCK - 1) // BLOCK, (k + BLOCK - 1) // BLOCK):
        raise ValueError(f"block scale {tuple(scale.shape)} does not fit weight {(n, k)}")
    block_scale = scale.to(torch.float32)
    if not torch.isfinite(block_scale).all():
        raise ValueError("native linear has a non-finite (e8m0 NaN) block scale")
    block = block_scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    x = weight.to(torch.float32) * block[:n, :k]
    if not torch.isfinite(x).all():
        raise ValueError("native linear has a non-finite weight")
    # power-of-two row scale: 2 ** ceil(log2(rowmax / 448)), by exponent arithmetic
    ratio = x.abs().amax(dim=1) / FP8_MAX
    mantissa, exponent = torch.frexp(ratio)  # ratio = mantissa * 2**exponent, mantissa in [0.5, 1)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    exponent = torch.where(ratio == 0, torch.zeros_like(exponent), exponent)
    row_scale = torch.ldexp(torch.ones_like(ratio), exponent)
    q = (x / row_scale[:, None]).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, row_scale.reshape(n, 1)


def requant_weights(weights, expected: int, rank: str = ""):
    """Wrap `weights`, an iterator of (name, tensor): the eligible linears come
    out converted (`X.weight` FP8, `X.weight_scale` F32 [N, 1]), the rest as
    they are. A weight and its block scale may arrive in either order and from
    different shards; the first of a pair waits for the second. At the end the
    number of converted linears must be `expected` and none may wait; the counts
    and the CPU time of the conversions are logged."""
    waiting: dict[str, tuple[str, torch.Tensor]] = {}
    converted = kept = 0
    seconds = 0.0
    for name, tensor in weights:
        kind = is_eligible(name)
        if kind is None:
            kept += 1
            yield name, tensor
            continue
        stem = name[: -len(kind) - 1]
        other = waiting.pop(stem, None)
        if other is None:
            waiting[stem] = (kind, tensor)
            continue
        if other[0] == kind:
            raise ValueError(f"{name} appears twice in the checkpoint")
        weight, scale = (tensor, other[1]) if kind == "weight" else (other[1], tensor)
        t0 = time.perf_counter()
        q, row_scale = convert_linear(weight, scale)
        seconds += time.perf_counter() - t0
        converted += 1
        yield stem + ".weight", q
        yield stem + ".weight_scale", row_scale
    if waiting:
        raise ValueError(
            "native linears without their weight or block scale: "
            + ", ".join(sorted(waiting)[:8])
        )
    logger.info(
        "fix8 FP4PTPC online (native checkpoint): converted %d dense linears to per-channel FP8 "
        "(expected %d), passed %d other tensors through unchanged, conversion CPU time %.2f s %s",
        converted, expected, kept, seconds, rank,
    )
    if converted != expected:
        raise ValueError(
            f"FP4PTPC online conversion converted {converted} linears, the schema has {expected}"
        )


def expected_conversions(schema) -> int:
    """How many linears a native checkpoint's schema (`checkpoint_schema` with
    `fp4ptpc_online`) holds that this module converts."""
    return sum(1 for name in schema if is_eligible(name) == "scale")
