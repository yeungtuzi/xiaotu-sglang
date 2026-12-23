"""Decoupled DSpark draft_gamma (native 5) vs Target verify_stride (12) for Superblocks.

Adapted from XTier v0.2.5 (`dspark_superblock.py`) to SGLang `98fce73d` with
TP=2 deadlock-safe broadcast synchronization on CUDA graph tier decisions.

When launched with default `--speculative-dspark-block-size 5` (verify_gamma=5),
`resolve_draft_gamma` returns None and every function in this module is a
zero-overhead no-op. When launched with a wider verify block (e.g.
`--speculative-dspark-block-size 11`, stride=12), the draft side stays pinned
to the checkpoint's native `dspark_block_size=5` while ordinary prose steps
replay the compact 6-token target graph and Recall superblock hits open up to
the 12-token verify graph.
"""
from __future__ import annotations

import dataclasses
import logging
import os
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_step_state: Dict[str, object] = {
    "tier_hint": None,
    "max_req_keep": None,
    "draft_gamma": None,
    "verify_gamma": None,
    "gpu_hit_host": None,
    "gpu_hit_ev": None,
    "gpu_hit_armed": False,
}


def is_superblock_enabled() -> bool:
    raw = os.environ.get("XTS_DSPARK_SUPERBLOCK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "")


def reset_superblock_state() -> None:
    """Reset module-level state (for unit tests)."""
    _step_state["tier_hint"] = None
    _step_state["max_req_keep"] = None
    _step_state["draft_gamma"] = None
    _step_state["verify_gamma"] = None
    _step_state["gpu_hit_host"] = None
    _step_state["gpu_hit_ev"] = None
    _step_state["gpu_hit_armed"] = False


def resolve_draft_gamma(
    draft_hf_config=None,
    verify_gamma: Optional[int] = None,
) -> Optional[int]:
    """Return decoupled draft_gamma (< verify_gamma), or None if not decoupled."""
    if not is_superblock_enabled() or verify_gamma is None or int(verify_gamma) < 2:
        return None
    vg = int(verify_gamma)
    raw = os.environ.get("XTS_DSPARK_DRAFT_GAMMA", "").strip()
    if raw:
        try:
            dg = int(raw)
            return dg if 1 <= dg < vg else None
        except ValueError:
            pass
    blk = None
    if draft_hf_config is not None:
        blk = getattr(draft_hf_config, "dspark_block_size", None)
        if blk is None:
            blk = getattr(draft_hf_config, "block_size", None)
        if blk is None and isinstance(draft_hf_config, dict):
            blk = draft_hf_config.get("dspark_block_size") or draft_hf_config.get("block_size")
    if blk is not None:
        try:
            dg = int(blk)
            if 1 <= dg < vg:
                return dg
        except (TypeError, ValueError):
            pass
    return None


def set_tier_hint(tier: Optional[int], max_req_keep: Optional[int] = None) -> None:
    _step_state["tier_hint"] = None if tier is None else int(tier)
    _step_state["max_req_keep"] = None if max_req_keep is None else int(max_req_keep)


def get_tier_hint() -> Optional[int]:
    v = _step_state["tier_hint"]
    return None if v is None else int(v)


def get_max_req_keep() -> Optional[int]:
    v = _step_state["max_req_keep"]
    return None if v is None else int(v)


def get_decoupled_gammas() -> Tuple[Optional[int], Optional[int]]:
    return _step_state["draft_gamma"], _step_state["verify_gamma"]


def clear_gpu_superblock_hit() -> None:
    _step_state["gpu_hit_armed"] = False


def poll_prev_gpu_superblock_hit(
    *,
    tp_group=None,
    tp_rank: int = 0,
) -> bool:
    """Zero-sync 1-step async check of prior superblock hit, TP-synced to prevent graph divergence."""
    hit = False
    is_rank0 = int(tp_rank) == 0
    if is_rank0 and bool(_step_state["gpu_hit_armed"]):
        ev = _step_state["gpu_hit_ev"]
        host = _step_state["gpu_hit_host"]
        if host is not None and (ev is None or ev.query()):
            _step_state["gpu_hit_armed"] = False
            hit = int(host[0].item()) != 0
    elif not is_rank0:
        _step_state["gpu_hit_armed"] = False

    world_size = int(getattr(tp_group, "world_size", 1)) if tp_group is not None else 1
    if world_size > 1:
        cpu_group = getattr(tp_group, "cpu_group", None)
        if cpu_group is None:
            # Fail closed across all ranks so TP ranks can never diverge on CUDA graph tier.
            return False
        import torch.distributed as dist

        buf = torch.tensor([1 if (is_rank0 and hit) else 0], dtype=torch.int32)
        ranks = getattr(tp_group, "ranks", None)
        src = int(ranks[0]) if ranks else 0
        try:
            dist.broadcast(buf, src=src, group=cpu_group)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[xts-superblock] cpu_group broadcast failed (%s); falling back to base tier",
                exc,
            )
            return False
        return int(buf[0].item()) != 0

    return hit


def record_gpu_superblock_hit_async(
    override_row: torch.Tensor,
    min_col: int = 6,
    *,
    tp_rank: int = 0,
) -> None:
    """Async copy 1-int superblock-hit indicator on rank 0 for the next decode step."""
    if int(tp_rank) != 0 or override_row is None or int(override_row.shape[-1]) <= int(min_col):
        return
    flag = override_row[..., int(min_col) :].bool().any().to(torch.int32).view(1)
    if override_row.is_cuda:
        if _step_state["gpu_hit_host"] is None:
            _step_state["gpu_hit_host"] = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
            _step_state["gpu_hit_ev"] = torch.cuda.Event()
        host = _step_state["gpu_hit_host"]
        ev = _step_state["gpu_hit_ev"]
        host.copy_(flag, non_blocking=True)
        ev.record(torch.cuda.current_stream(override_row.device))
    else:
        if _step_state["gpu_hit_host"] is None:
            _step_state["gpu_hit_host"] = torch.zeros((1,), dtype=torch.int32)
            _step_state["gpu_hit_ev"] = None
        _step_state["gpu_hit_host"].copy_(flag)
    _step_state["gpu_hit_armed"] = True


def update_superblock_tier_hint(
    worker,
    bs: int,
    *,
    tp_group=None,
    tp_rank: int = 0,
) -> None:
    """Publish CPU-known CUDA-graph tier hint for the current verify step."""
    dg = getattr(worker, "_xts_draft_gamma", None)
    vg = getattr(worker, "_xts_verify_gamma", None)
    if dg is None or vg is None or int(dg) >= int(vg):
        set_tier_hint(None, None)
        return
    dg = int(dg)
    vg = int(vg)
    base_tier = dg + 1
    wide_tier = vg + 1
    if int(bs) == 1:
        hit = poll_prev_gpu_superblock_hit(tp_group=tp_group, tp_rank=tp_rank)
        if hit:
            set_tier_hint(wide_tier, max_req_keep=vg)
        else:
            set_tier_hint(base_tier, max_req_keep=dg)
    else:
        clear_gpu_superblock_hit()
        set_tier_hint(int(bs) * base_tier, max_req_keep=dg)


class _WidenBuffers:
    """Persistent staging buffers for widening [bs, draft_gamma] -> [bs, verify_gamma]."""

    def __init__(self, max_bs: int, draft_gamma: int, verify_gamma: int, device) -> None:
        self.max_bs = int(max_bs)
        self.draft_gamma = int(draft_gamma)
        self.verify_gamma = int(verify_gamma)
        self.device = device
        self.draft_tokens = torch.zeros((self.max_bs, self.verify_gamma), dtype=torch.int64, device=device)
        self.confidence = torch.zeros((self.max_bs, self.verify_gamma), dtype=torch.float32, device=device)
        self.corrected_logits: Optional[torch.Tensor] = None
        self._logits_shape: Optional[tuple] = None

    def ensure_logits(self, src: torch.Tensor) -> torch.Tensor:
        vocab = int(src.shape[2])
        key = (self.max_bs, self.verify_gamma, vocab, src.dtype)
        if self.corrected_logits is None or self._logits_shape != key:
            buf = torch.full(
                (self.max_bs, self.verify_gamma, vocab),
                float("-inf"),
                dtype=src.dtype,
                device=self.device,
            )
            # Valid token-0 one-hot in extension slots prevents all-(-inf) SoftmaxTemp NaNs.
            buf[:, self.draft_gamma :, 0] = 0.0
            self.corrected_logits = buf
            self._logits_shape = key
        return self.corrected_logits


def _rebuild_struct(obj, updates: dict):
    """Rebuild msgspec.Struct, dataclass, or SimpleNamespace with updated fields."""
    cls = type(obj)
    if hasattr(cls, "__struct_fields__"):
        kwargs = {f: getattr(obj, f) for f in cls.__struct_fields__}
        kwargs.update(updates)
        return cls(**kwargs)
    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **updates)
    kwargs = dict(vars(obj))
    kwargs.update(updates)
    return cls(**kwargs)


def widen_proposal(
    worker,
    proposal,
    confidence: Optional[torch.Tensor],
    bs: int,
) -> Tuple[object, Optional[torch.Tensor], Optional[int]]:
    """Widen draft_gamma proposal + confidence into verify_gamma buffers.

    Returns ``(wide_proposal, wide_confidence, neural_gamma)``. When decoupling is
    inactive, returns ``(proposal, confidence, None)`` untouched.
    """
    dg = getattr(worker, "_xts_draft_gamma", None)
    vg = getattr(worker, "_xts_verify_gamma", None)
    if dg is None or vg is None or int(dg) >= int(vg):
        return proposal, confidence, None
    dg = int(dg)
    vg = int(vg)
    bs = int(bs)
    dblk = proposal.draft_block
    dt_narrow = dblk.draft_tokens
    if dt_narrow is None or int(dt_narrow.shape[1]) >= vg:
        return proposal, confidence, None

    bufs: Optional[_WidenBuffers] = getattr(worker, "_xts_widen_bufs", None)
    if bufs is None or bufs.max_bs < bs or bufs.verify_gamma != vg or bufs.draft_gamma != dg:
        vex = getattr(worker, "_verify_executor", None)
        epi = getattr(worker, "_verify_epilogue", None) or (
            getattr(vex, "verify_epilogue", None) if vex is not None else None
        )
        max_bs = max(bs, int(getattr(epi, "max_bs", 8) or 8))
        bufs = _WidenBuffers(max_bs, dg, vg, dt_narrow.device)
        worker._xts_widen_bufs = bufs

    dt = bufs.draft_tokens[:bs]
    dt[:, :dg].copy_(dt_narrow[:bs, :dg])
    dt[:, dg:].zero_()

    wide_conf = confidence
    if confidence is not None and confidence.ndim == 2 and int(confidence.shape[1]) == dg:
        wide_conf = bufs.confidence[:bs]
        wide_conf[:, :dg].copy_(confidence[:bs, :dg])
        wide_conf[:, dg:].zero_()

    cl_wide = None
    if dblk.corrected_logits is not None:
        cl_buf = bufs.ensure_logits(dblk.corrected_logits)
        cl_wide = cl_buf[:bs]
        cl_wide[:, :dg, :].copy_(dblk.corrected_logits[:bs, :dg, :])
        cl_wide[:, dg:, :].fill_(float("-inf"))
        cl_wide[:, dg:, 0].zero_()

    wide_blk = _rebuild_struct(
        dblk,
        {
            "draft_tokens": dt,
            "corrected_logits": cl_wide,
        },
    )
    prop_updates = {"draft_block": wide_blk}
    if hasattr(proposal, "confidence"):
        prop_updates["confidence"] = wide_conf
    wide_prop = _rebuild_struct(proposal, prop_updates)
    return wide_prop, wide_conf, dg


def maybe_resolve_draft_model_gamma(
    draft_model,
    speculative_num_draft_tokens: Optional[int] = None,
) -> Optional[int]:
    """Pin DeepseekV4ForCausalLMDSpark draft gamma/block_size to native dspark_block_size when decoupled."""
    if not is_superblock_enabled():
        return None
    if speculative_num_draft_tokens is None:
        try:
            from sglang.srt.runtime_context import get_spec

            speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        except Exception:
            return None
    if speculative_num_draft_tokens is None or int(speculative_num_draft_tokens) < 3:
        return None
    vg = int(speculative_num_draft_tokens) - 1
    dg = resolve_draft_gamma(getattr(draft_model, "config", None), vg)
    if dg is None:
        return None
    if int(getattr(draft_model, "gamma", dg)) != dg:
        logger.info(
            "[xts-superblock] draft model init gamma %s -> %d (verify_gamma=%d)",
            getattr(draft_model, "gamma", None),
            dg,
            vg,
        )
        draft_model.gamma = dg
        draft_model.block_size = dg
        ch = getattr(draft_model, "confidence_head", None)
        if ch is not None and hasattr(ch, "gamma"):
            ch.gamma = dg
    return dg


def resolve_draft_decode_num_tokens_per_req(
    hf_config,
    num_draft_tokens: Optional[int],
    sample_from_anchor: bool,
) -> Optional[int]:
    """Return decoupled draft runner tokens/req when verify stride exceeds native draft block size."""
    if not is_superblock_enabled():
        return None
    if num_draft_tokens is None:
        try:
            from sglang.srt.runtime_context import get_spec

            num_draft_tokens = get_spec().speculative_num_draft_tokens
        except Exception:
            return None
    if num_draft_tokens is None or int(num_draft_tokens) < 3:
        return None
    dg = resolve_draft_gamma(hf_config, int(num_draft_tokens) - 1)
    if dg is None:
        return None
    return int(dg) if sample_from_anchor else int(dg) + 1


def maybe_decouple_dspark_worker(worker) -> Optional[Tuple[int, int]]:
    """Decouple DSparkWorkerV2 proposer to native draft_gamma while keeping target verify at verify_stride."""
    if not is_superblock_enabled() or not getattr(worker, "_hosts_draft", True):
        return None
    vg = int(worker.gamma)
    hf_cfg = worker.draft_model_runner.model_config.hf_config
    dg = resolve_draft_gamma(hf_cfg, vg)
    if dg is None or dg >= vg:
        return None
    from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info

    draft_q = dg if bool(worker.sample_from_anchor) else (dg + 1)
    worker._draft_block_spec_info = make_draft_block_spec_info(
        draft_token_num=int(draft_q), device=worker.device
    )
    prop = worker._proposer
    prop.gamma = dg
    prop.query_token_num = draft_q
    prop._draft_block_spec_info = worker._draft_block_spec_info
    prop._draft_block_ids_buf = None
    worker._xts_draft_gamma = dg
    worker._xts_verify_gamma = vg
    _step_state["draft_gamma"] = dg
    _step_state["verify_gamma"] = vg
    logger.info(
        "[xts-superblock] decoupled DSpark draft_gamma=%d (query=%d) vs target verify_gamma=%d (stride=%d)",
        dg,
        draft_q,
        vg,
        worker.verify_num_draft_tokens,
    )
    return (dg, vg)


def filter_superblock_capture_buckets(
    buckets: List[int],
    capture_bs: List[int],
    captured_req_width: int,
    extra_tiers: Optional[List[int]] = None,
    draft_hf_config=None,
) -> List[int]:
    """Prune unused wide ragged-verify tiers when decoupled (e.g. skip 48/60/96+ tiers for stride=12)."""
    if not is_superblock_enabled() or not buckets:
        return sorted({int(x) for x in buckets if int(x) > 0})
    real_w = int(captured_req_width)
    dg = resolve_draft_gamma(draft_hf_config, real_w - 1) if real_w >= 3 else None
    if dg is None:
        raw = os.environ.get("XTS_DSPARK_DRAFT_GAMMA", "").strip()
        if raw.isdigit() and 1 <= int(raw) < real_w - 1:
            dg = int(raw)
        elif real_w > 6:
            dg = 5
    if dg is None or dg >= real_w - 1:
        merged = sorted({int(x) for x in buckets if int(x) > 0} | {int(t) for t in (extra_tiers or []) if int(t) > 0})
        return merged
    base_w = dg + 1
    extras = [int(t) for t in (extra_tiers or []) if int(t) > 0]
    bs_tiers = [int(bs) * base_w for bs in capture_bs if int(bs) > 0]
    cap_max = max([real_w] + bs_tiers + extras)
    keep = {t for t in bs_tiers if t <= cap_max}
    keep.add(real_w)
    keep.update(t for t in extras if t <= cap_max)
    out = sorted(keep)
    return out
