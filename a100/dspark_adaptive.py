"""BS-adaptive Dynamic DSPARK policy for A100 SM80 (`RaggedVerifyMode.COMPACT`).

Adapts `verify_tokens_per_req` and optional `bypass_draft` (`k=1` target-only
decode with draft KV sync preserved via `inject_ragged`) by active batch size.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
_TRUNCATE_LOGGED = False


def get_dspark_truncate_threshold() -> float:
    """Return confidence-survival cutoff in [0.0, 1.0] (0 disables truncation)."""
    raw = os.environ.get("XTS_DSPARK_TRUNCATE", "0.25").strip().lower()
    if not raw or raw in ("0", "0.0", "off", "false", "none"):
        return 0.0
    val = float(raw)
    return max(0.0, min(1.0, val))


def reset_truncate_log_state() -> None:
    """Reset one-shot truncation banner logging (for unit tests)."""
    global _TRUNCATE_LOGGED
    _TRUNCATE_LOGGED = False


def maybe_truncate_compact_layout(
    layout,
    confidence: Optional[torch.Tensor],
    *,
    verify_num_draft_tokens: int,
    tp_sync=None,
    bypass_draft: bool = False,
    min_verify_len: int = 1,
    tp_rank: int = 0,
):
    """Clamp compact RaggedVerifyLayout per-request verify lengths on GPU without CPU sync."""
    global _TRUNCATE_LOGGED
    thresh = get_dspark_truncate_threshold()
    if (
        thresh <= 0.0
        or bypass_draft
        or layout is None
        or confidence is None
        or getattr(layout, "verify_lens", None) is None
        or not hasattr(type(layout), "from_verify_lens_device")
    ):
        return layout
    if (
        confidence.ndim != 2
        or int(confidence.shape[0]) != int(layout.verify_lens.shape[0])
        or int(confidence.shape[1]) + 1 != int(verify_num_draft_tokens)
    ):
        return layout

    survival = torch.cumprod(confidence.float(), dim=1)
    keep = (survival >= thresh).sum(dim=1).clamp_(min=1)
    floor = max(1, int(min_verify_len))
    cap = (keep + 1).clamp_(min=floor).to(dtype=layout.verify_lens.dtype)
    clamped = torch.minimum(layout.verify_lens, cap)
    if tp_sync is not None:
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, clamped)
    if int(tp_rank) == 0 and not _TRUNCATE_LOGGED:
        _TRUNCATE_LOGGED = True
        logger.info(
            "[xts-dspark-truncate] Pure-GPU compact confidence truncation active (threshold=%.3f)",
            thresh,
        )
    return type(layout).from_verify_lens_device(
        verify_lens=clamped,
        graph_num_tokens=int(layout.graph_num_tokens),
    )


@dataclass(frozen=True)
class AdaptiveDSparkDecision:
    verify_tokens_per_req: int
    bypass_draft: bool = False


@dataclass(frozen=True)
class _PolicyBucket:
    min_bs: int
    max_bs: int
    decision: AdaptiveDSparkDecision


class AdaptiveDSparkPolicy:
    """Loaded BS-bucketed verify/bypass policy from JSON config."""

    def __init__(
        self,
        *,
        config_path: str,
        default: AdaptiveDSparkDecision,
        buckets: List[_PolicyBucket],
        capture_token_tiers: List[int],
    ) -> None:
        self.config_path = config_path
        self.default = default
        self.buckets = buckets
        self.capture_token_tiers = sorted({int(t) for t in capture_token_tiers if int(t) > 0})
        self._last_logged_mode: Optional[Tuple[int, bool]] = None

    @classmethod
    def from_json_file(cls, path: str) -> "AdaptiveDSparkPolicy":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        d_raw = data.get("default", {})
        default = AdaptiveDSparkDecision(
            verify_tokens_per_req=max(1, int(d_raw.get("verify_tokens_per_req", 6))),
            bypass_draft=bool(d_raw.get("bypass_draft", False)),
        )
        buckets: List[_PolicyBucket] = []
        for b in data.get("buckets", []):
            bypass = bool(b.get("bypass_draft", False))
            k = 1 if bypass else max(1, int(b.get("verify_tokens_per_req", default.verify_tokens_per_req)))
            buckets.append(
                _PolicyBucket(
                    min_bs=int(b["min_bs"]),
                    max_bs=int(b["max_bs"]),
                    decision=AdaptiveDSparkDecision(verify_tokens_per_req=k, bypass_draft=bypass),
                )
            )
        tiers = [int(t) for t in data.get("capture_token_tiers", [])]
        return cls(
            config_path=path,
            default=default,
            buckets=buckets,
            capture_token_tiers=tiers,
        )

    def select(self, bs: int, max_k: int, *, tp_rank: int = 0) -> AdaptiveDSparkDecision:
        dec = self.default
        for b in self.buckets:
            if b.min_bs <= bs <= b.max_bs:
                dec = b.decision
                break
        if dec.bypass_draft:
            eff = AdaptiveDSparkDecision(verify_tokens_per_req=1, bypass_draft=True)
        else:
            clamped_k = max(1, min(int(max_k), int(dec.verify_tokens_per_req)))
            eff = AdaptiveDSparkDecision(verify_tokens_per_req=clamped_k, bypass_draft=False)
        mode_key = (eff.verify_tokens_per_req, eff.bypass_draft)
        if tp_rank == 0 and self._last_logged_mode != mode_key:
            self._last_logged_mode = mode_key
            logger.info(
                "[xts-dspark-adaptive] bs=%d -> verify_tokens_per_req=%d bypass_draft=%s",
                bs,
                eff.verify_tokens_per_req,
                eff.bypass_draft,
            )
        return eff

    def extra_capture_token_tiers(self, max_tokens: int) -> List[int]:
        limit = int(max_tokens)
        if limit <= 0:
            return []
        return [t for t in self.capture_token_tiers if 1 <= t <= limit]


_POLICY_CACHE_KEY: Optional[str] = None
_POLICY_CACHE_VAL: Optional[AdaptiveDSparkPolicy] = None


def reset_adaptive_dspark_policy_cache() -> None:
    global _POLICY_CACHE_KEY, _POLICY_CACHE_VAL
    _POLICY_CACHE_KEY = None
    _POLICY_CACHE_VAL = None


def get_adaptive_dspark_policy() -> Optional[AdaptiveDSparkPolicy]:
    """Return cached AdaptiveDSparkPolicy if `XTS_DSPARK_ADAPTIVE_CONFIG` points to an existing JSON."""
    global _POLICY_CACHE_KEY, _POLICY_CACHE_VAL
    raw = os.environ.get("XTS_DSPARK_ADAPTIVE_CONFIG", "").strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        _POLICY_CACHE_KEY = raw
        _POLICY_CACHE_VAL = None
        return None
    if _POLICY_CACHE_KEY == raw and _POLICY_CACHE_VAL is not None:
        return _POLICY_CACHE_VAL
    if not os.path.isfile(raw):
        logger.warning("[xts-dspark-adaptive] Config file not found: %s", raw)
        _POLICY_CACHE_KEY = raw
        _POLICY_CACHE_VAL = None
        return None
    policy = AdaptiveDSparkPolicy.from_json_file(raw)
    _POLICY_CACHE_KEY = raw
    _POLICY_CACHE_VAL = policy
    return policy
