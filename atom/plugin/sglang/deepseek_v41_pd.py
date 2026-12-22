# SPDX-License-Identifier: MIT
"""PD disaggregation (1 prefill + 1 decode server) for DeepSeek-V4.1 on the SGLang plugin.

SGLang owns scheduling, bootstrap and the Mooncake KV manager; ATOM owns the pool.
The proxy pool's arena is a set of page-addressed regions (the compressed KV
sources and the index planes: SGLang page id == ATOM PAGE id) and slot-addressed
regions (the window rings, compressor rings and cursor of one request:
STATE slot == ``req_pool_idx``). This module declares both to SGLang's KV manager:

- the page regions as the pool's KV buffers (``get_contiguous_buf_infos``), one
  entry per region, item length = bytes of one page;
- the slot regions as one ``StateType.REQUEST_ROW`` component, item length =
  bytes of one slot; SGLang's payload for it is ``[req_pool_idx]`` on both sides,
  so the prefill slot is copied into the decode slot.

The decode server then starts the request with a plain DECODE row (SGLang's
PREBUILT batch runs no forward): the transferred cursor is what
``PagedAttentionCache.prepare_state`` checks.

``ATOM_V41_PD_VERIFY_DIR`` (same local directory on P and D) installs a byte
check of every registered region; it runs for the requests that arrive while
``<dir>/ENABLE`` exists (a diagnostic that synchronizes and copies to the CPU,
never for performance runs: remove the file for those).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("atom")

PD_VERIFY_ENV = "ATOM_V41_PD_VERIFY_DIR"
# Alignment filler the cache reports beside the data; nothing reads it.
_PADDING = ("page.padding", "state.padding")


# --- Launch contract ---


def pd_launch_refusals(disagg, memory, parallel, spec, sglang_envs=None) -> list:
    """What PD cannot run beside on this bridge, empty for a non-PD launch.

    DP attention, a MoE all-to-all backend and decode context parallelism stay
    refused for every launch by the caller; these are the PD-only ones."""
    if str(getattr(disagg, "disaggregation_mode", "null")) == "null":
        return []
    mode = str(disagg.disaggregation_mode)
    backend = str(getattr(disagg, "disaggregation_transfer_backend", "mooncake"))
    staging = False
    if sglang_envs is not None:
        staging = bool(sglang_envs.SGLANG_DISAGG_STAGING_BUFFER.get())
    checks = (
        (f"PD with transfer backend {backend} (mooncake only)", backend != "mooncake"),
        (
            "PD with radix cache (launch both servers with --disable-radix-cache)",
            not memory.disable_radix_cache,
        ),
        (
            "--disaggregation-decode-enable-radix-cache",
            bool(getattr(disagg, "disaggregation_decode_enable_radix_cache", False)),
        ),
        ("PD with speculative decoding", spec.speculative_algorithm is not None),
        ("PD with pipeline parallelism (--pp-size > 1)", int(parallel.pp_size) != 1),
        ("--enable-pd-role-switch", bool(getattr(disagg, "enable_pd_role_switch", False))),
        (
            "--disaggregation-enable-kv-checksum (use "
            f"{PD_VERIFY_ENV} for a byte check)",
            bool(getattr(disagg, "disaggregation_enable_kv_checksum", False)),
        ),
        ("SGLANG_DISAGG_STAGING_BUFFER", staging),
        ("HiSparse with PD", bool(getattr(memory, "enable_hisparse", False))),
        (
            "--disaggregation-decode-enable-offload-kvcache",
            bool(getattr(disagg, "disaggregation_decode_enable_offload_kvcache", False)),
        ),
        (
            "a PD decode server without --disaggregation-decode-retraction-backup "
            "none (a retracted request must abort, not re-enter through EXTEND)",
            mode == "decode"
            and getattr(disagg, "disaggregation_decode_retraction_backup", None)
            != "none",
        ),
    )
    return [name for name, enabled in checks if enabled]


def decode_extra_slots(disagg) -> int:
    """STATE slots a decode server's ``DecodeReqToTokenPool`` holds beyond
    ``max_running_requests`` (SGLang's pre-allocation for requests in transfer;
    resolved by its argument hook before the pool is sized)."""
    if str(getattr(disagg, "disaggregation_mode", "null")) != "decode":
        return 0
    return int(getattr(disagg, "disaggregation_decode_extra_slots", 0) or 0)


# --- Regions ---


def pd_regions(cache):
    """``(kv, state)``: named tensors of the arena's page-addressed and
    slot-addressed regions, in an order that depends on the geometry only.

    Every tensor is dense in its first dimension (one row per PAGE or slot)."""
    kv = [
        (f"page.{name}", t) for name, t in cache.page_regions if name not in _PADDING
    ]
    for owner, planes in cache.index_planes.items():
        kv.extend((f"index.{owner}.{i}", plane) for i, plane in enumerate(planes))
    state = [(name, t) for name, t in cache.state_regions if name not in _PADDING]
    return kv, state


def _buf_infos(regions):
    ptrs, lens, items = [], [], []
    for name, t in regions:
        item = t.stride(0) * t.element_size()
        if not t.is_contiguous() or t.nbytes != t.shape[0] * item:
            raise RuntimeError(f"PD region {name} is not dense in its first dimension")
        ptrs.append(t.data_ptr())
        lens.append(t.nbytes)
        items.append(item)
    return ptrs, lens, items


def kv_buf_infos(pool):
    """The pool's KV buffers for SGLang's KV manager."""
    cache = getattr(pool, "atom_cache", None)
    if cache is None or getattr(pool, "is_atom_v41_draft_proxy", False):
        # Nothing page-addressed to declare (the DSpark draft owns no bytes).
        return ([pool.raw_arena.data_ptr()], [pool.raw_arena.nbytes], [1])
    return _buf_infos(pd_regions(cache)[0])


def state_buf_infos(pool):
    return _buf_infos(pd_regions(pool.atom_cache)[1])


def pd_kv_layout(pool) -> str:
    """What both PD peers must share (SGLang compares it at the handshake):
    the byte layout of every region, named by the geometry."""
    return pool.atom_cache.geometry.layout_id


def replace_state_components(kv_args, pool) -> None:
    """After SGLang's ``setup_state_kv_args``: drop the empty SWA component the
    proxy pool's base class registers, declare the slot regions as
    ``REQUEST_ROW``."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import append_state_component

    fields = (
        "state_types",
        "state_data_ptrs",
        "state_data_lens",
        "state_item_lens",
        "state_dim_per_tensor",
        "state_conv_shard_groups",
        "state_slice_outer_counts",
        "state_layer_ids",
    )
    keep = [
        i
        for i, kind in enumerate(kv_args.state_types)
        if not (kind == StateType.SWA and not kv_args.state_data_ptrs[i])
    ]
    for field in fields:
        values = getattr(kv_args, field)
        setattr(kv_args, field, [values[i] for i in keep])
    ptrs, lens, items = state_buf_infos(pool)
    append_state_component(kv_args, StateType.REQUEST_ROW, ptrs, lens, items)
    logger.info(
        "ATOM V4.1 PD registered %d KV regions and %d request-row state regions",
        len(kv_args.kv_data_ptrs),
        len(ptrs),
    )


def restore_decode_capacity(cls) -> None:
    """A decode server's pre-allocation queue clamps its token capacity to the
    model runner's ``swa_max_total_num_tokens`` when the worker is hybrid-SWA
    and the allocator has no SWA tail pre-allocation. The proxy pool has no SWA
    token pool (the window is the STATE ring; the sizing reports 0 SWA tokens),
    so every request would be refused as exceeding a capacity of 0. Keep the
    full-token capacity SGLang passed in."""
    import inspect

    original = cls.__init__
    if getattr(original, "_atom_v41_pd", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if getattr(self.token_to_kv_pool, "is_atom_v41_proxy_pool", False):
            given = signature.bind(self, *args, **kwargs).arguments["max_total_num_tokens"]
            self.max_total_num_tokens = given

    init._atom_v41_pd = True
    cls.__init__ = init


def install_v41_pd_patch() -> None:
    """Patch SGLang's PD state setup for the V4.1 proxy pool (PD launches only)."""
    from sglang.srt.runtime_context import get_disagg

    if str(get_disagg().disaggregation_mode) == "null":
        return
    from sglang.srt.disaggregation import decode, prefill, utils

    original = utils.setup_state_kv_args
    if getattr(original, "_atom_v41_pd", False):
        return

    @functools.wraps(original)
    def setup(
        kv_args,
        token_to_kv_pool,
        draft_token_to_kv_pool=None,
        total_kv_layers=None,
        req_to_token_pool=None,
    ):
        original(
            kv_args,
            token_to_kv_pool,
            draft_token_to_kv_pool,
            total_kv_layers,
            req_to_token_pool,
        )
        if getattr(token_to_kv_pool, "is_atom_v41_proxy_pool", False):
            replace_state_components(kv_args, token_to_kv_pool)

    setup._atom_v41_pd = True
    utils.setup_state_kv_args = setup
    restore_decode_capacity(decode.DecodePreallocQueue)
    # Both modules imported the name already.
    prefill.setup_state_kv_args = setup
    decode.setup_state_kv_args = setup
    install_verify_hooks()


# --- Byte verification (diagnostic) ---


def _hash_rows(tensor, rows):
    import torch

    selected = tensor.index_select(0, rows.to(tensor.device)).contiguous()
    raw = selected.view(torch.uint8).cpu().numpy().tobytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def region_records(pool, pages, slot):
    """Per registered region, the hash of this request's rows: its pages for a
    page region, its STATE slot for a slot region."""
    import torch

    kv, state = pd_regions(pool.atom_cache)
    page_rows = pages.to(torch.int64)
    slot_rows = torch.tensor([int(slot)], dtype=torch.int64)
    records = {}
    for name, t in kv:
        records[name] = _hash_rows(t, page_rows)
    for name, t in state:
        records[f"slot.{name}"] = _hash_rows(t, slot_rows)
    return records


def verify_enabled() -> bool:
    """The byte check runs while ``<ATOM_V41_PD_VERIFY_DIR>/ENABLE`` exists, so one
    server start can serve checked and unchecked requests (create or remove the
    file; a request is checked on both sides only if it was on the prefill side)."""
    root = os.environ.get(PD_VERIFY_ENV)
    return bool(root) and os.path.exists(os.path.join(root, "ENABLE"))


def verify_request(scheduler, req, role):
    import torch
    from sglang.srt.disaggregation.checksum import (
        is_health_check_req,
        page_indices_for_request,
    )
    from sglang.srt.disaggregation.utils import _is_fake_transfer
    from sglang.srt.runtime_context import get_parallel

    if is_health_check_req(req) or _is_fake_transfer(req):
        return
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    pages = page_indices_for_request(scheduler, req, len(req.origin_input_ids))
    # Wait for all source computation / destination writes before reading. The
    # decode hook runs after the transfer completed and before the first decode.
    torch.cuda.synchronize()
    records = region_records(pool, pages, req.kv.req_pool_idx)
    rank = get_parallel().tp_rank
    root = Path(os.environ[PD_VERIFY_ENV])
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{int(req.bootstrap_room)}.tp{rank}"
    result = {
        "bootstrap_room": int(req.bootstrap_room),
        "rank": rank,
        "role": role,
        "prompt_tokens": len(req.origin_input_ids),
        "pages": pages.cpu().tolist(),
        "slot": int(req.kv.req_pool_idx),
        "records": records,
    }
    if role == "decode":
        recorded = root / f"{stem}.prefill.json"
        if not recorded.exists():
            return  # the prefill side did not check this request
        expected = json.loads(recorded.read_text())
        result["mismatches"] = [
            k for k in records if records[k] != expected["records"].get(k)
        ]
        result["matched"] = records == expected["records"]
    destination = root / f"{stem}.{role}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1) + "\n")
    temporary.replace(destination)
    if role == "decode":
        if not result["matched"]:
            # Reported, not raised: the run goes on and the files name the regions.
            logger.error(
                "ATOM V4.1 PD byte MISMATCH room=%s rank=%s regions=%s",
                req.bootstrap_room,
                rank,
                result["mismatches"],
            )
        else:
            logger.info(
                "ATOM V4.1 PD byte check ok: room=%s rank=%s regions=%d bytes=%d",
                req.bootstrap_room,
                rank,
                len(records),
                sum(x["bytes"] for x in records.values()),
            )


def install_verify_hooks() -> None:
    if not os.environ.get(PD_VERIFY_ENV):
        return
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    original_send = SchedulerDisaggregationPrefillMixin.send_kv_chunk
    if getattr(original_send, "_atom_v41_verify", False):
        return
    original_verify = getattr(
        SchedulerDisaggregationDecodeMixin, "_verify_kv_checksums", None
    )
    if original_verify is None:
        raise RuntimeError(
            f"{PD_VERIFY_ENV} needs SGLang's _verify_kv_checksums hook, which "
            "this SGLang lacks; unset it"
        )

    @functools.wraps(original_send)
    def send(self, req, last_chunk=False, end_idx=None):
        if last_chunk and verify_enabled():
            verify_request(self, req, "prefill")
        return original_send(self, req, last_chunk=last_chunk, end_idx=end_idx)

    @functools.wraps(original_verify)
    def verify(self, batch):
        original_verify(self, batch)
        if verify_enabled():
            for req in batch.reqs:
                verify_request(self, req, "decode")

    send._atom_v41_verify = True
    SchedulerDisaggregationPrefillMixin.send_kv_chunk = send
    SchedulerDisaggregationDecodeMixin._verify_kv_checksums = verify
