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
_COST_VEC_CACHE: dict = {}


def is_dinkelbach_enabled() -> bool:
    """Return True if zero-sync Dinkelbach renewal-rate truncation is enabled."""
    raw = os.environ.get("XTS_DSPARK_DINKELBACH", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def reset_dinkelbach_cache() -> None:
    """Clear cached renewal-rate cost vectors (for unit tests)."""
    _COST_VEC_CACHE.clear()


def build_renewal_cost_vector(
    gamma: int,
    *,
    sps_table=None,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Build smooth per-verify-length step-cost vector C[0..gamma-1] (ms for verify_len = 2..gamma+1).

    Anchored to `sps_table.step_time(num_reqs=1, budget=k)` when available, else
    a calibrated 2x A100-PCIE-40GB + EPYC 9654 fallback curve. Smooths flat
    graph-tier plateaus linearly so `active_flags` MoE row skipping is priced accurately.
    """
    g = max(1, int(gamma))
    raw_ms: List[float] = []
    if sps_table is not None and hasattr(sps_table, "step_time"):
        for k in range(1, g + 1):
            raw_ms.append(float(sps_table.step_time(num_reqs=1, budget=k)) * 1e3)
    else:
        # Calibrated 2x A100-PCIE-40GB + EPYC 9654 DS41F-1214 fallback (ms/step).
        for k in range(1, g + 1):
            m = k + 1
            if m <= 2:
                raw_ms.append(38.0)
            elif m <= 6:
                raw_ms.append(56.6)
            elif m <= 12:
                raw_ms.append(82.0)
            else:
                raw_ms.append(82.0 + 4.2 * (m - 12))

    eff_ms = list(raw_ms)
    base = eff_ms[0]
    if g >= 5 and eff_ms[4] > base + 0.5:
        slope_lo = (eff_ms[4] - base) / 4.0
        for k in range(1, min(5, g)):
            eff_ms[k] = base + slope_lo * k
    if g >= 11 and eff_ms[10] > eff_ms[4] + 1.0:
        tier_base = eff_ms[4] + 0.60 * (eff_ms[10] - eff_ms[4])
        slope_hi = 0.40 * (eff_ms[10] - eff_ms[4]) / 6.0
        for k in range(5, g):
            eff_ms[k] = tier_base + slope_hi * (k - 4)
    return torch.tensor(eff_ms, dtype=torch.float32, device=device)


def dinkelbach_keep(
    confidence: torch.Tensor,
    cost_vec: torch.Tensor,
    max_keep: Optional[int] = None,
) -> torch.Tensor:
    """Exact zero-sync GPU renewal-rate maximizer: argmax_k (1 + sum_{j<=k} S_j) / C(k+1)."""
    g = int(confidence.shape[1])
    k_lim = g if max_keep is None else max(1, min(g, int(max_keep)))
    surv = torch.cumprod(confidence[:, :k_lim].float().clamp_(0.0, 1.0), dim=1)
    expected_toks = 1.0 + torch.cumsum(surv, dim=1)
    rates = expected_toks / cost_vec[:k_lim].to(device=confidence.device, dtype=torch.float32).unsqueeze(0)
    return (torch.argmax(rates, dim=1) + 1).to(torch.int32)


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


def _resolve_compact_tier(
    target_tokens: int,
    *,
    planner=None,
    capture_tiers: Optional[List[int]] = None,
) -> Optional[int]:
    if planner is not None and hasattr(planner, "_compact_graph_tier"):
        res = planner._compact_graph_tier(int(target_tokens))
        if res is not None:
            return int(res)
    tiers = capture_tiers
    if tiers is None and planner is not None:
        runner = getattr(planner, "model_runner", None)
        tiers = getattr(getattr(runner, "decode_cuda_graph_runner", None), "capture_num_tokens", None)
        if not tiers:
            tiers = getattr(getattr(runner, "graph_runner", None), "capture_num_tokens", None)
    if tiers:
        for t in sorted(int(x) for x in tiers):
            if t >= int(target_tokens):
                return t
    return None


def maybe_truncate_compact_layout(
    layout,
    confidence: Optional[torch.Tensor],
    *,
    verify_num_draft_tokens: int,
    tp_sync=None,
    bypass_draft: bool = False,
    min_verify_len: int = 1,
    tp_rank: int = 0,
    planner=None,
    tier_hint: Optional[int] = None,
    max_req_keep: Optional[int] = None,
    capture_tiers: Optional[List[int]] = None,
):
    """Clamp compact RaggedVerifyLayout per-request verify lengths on GPU without CPU sync."""
    global _TRUNCATE_LOGGED
    use_dink = is_dinkelbach_enabled()
    thresh = get_dspark_truncate_threshold()
    if (
        (not use_dink and thresh <= 0.0 and tier_hint is None and max_req_keep is None)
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

    bs = int(confidence.shape[0])
    gamma = int(confidence.shape[1])
    target_tier = int(layout.graph_num_tokens)
    k_lim = gamma if max_req_keep is None else max(1, min(gamma, int(max_req_keep)))

    if tier_hint is not None and 2 <= int(tier_hint) <= int(verify_num_draft_tokens) and bs == 1:
        resolved = _resolve_compact_tier(int(tier_hint), planner=planner, capture_tiers=capture_tiers)
        if resolved is not None and resolved <= int(verify_num_draft_tokens):
            target_tier = resolved
            k_lim = min(k_lim, resolved - 1)
    elif tier_hint is not None and max_req_keep is not None and int(max_req_keep) < gamma and bs >= 2:
        resolved = _resolve_compact_tier(int(tier_hint), planner=planner, capture_tiers=capture_tiers)
        if resolved is not None and resolved >= bs * (int(max_req_keep) + 1):
            target_tier = min(target_tier, resolved)

    if use_dink:
        sps_table = getattr(getattr(planner, "_budget_planner", None), "_sps_table", None) if planner is not None else None
        key = (gamma, id(sps_table), str(confidence.device))
        cost_vec = _COST_VEC_CACHE.get(key)
        if cost_vec is None:
            cost_vec = build_renewal_cost_vector(gamma, sps_table=sps_table, device=confidence.device)
            _COST_VEC_CACHE[key] = cost_vec
        keep = dinkelbach_keep(confidence, cost_vec, max_keep=k_lim)
    elif thresh > 0.0:
        survival = torch.cumprod(confidence[:, :k_lim].float(), dim=1)
        keep = (survival >= thresh).sum(dim=1).clamp_(min=1).to(torch.int32)
    else:
        keep = torch.full((bs,), k_lim, dtype=torch.int32, device=confidence.device)

    floor = max(1, int(min_verify_len))
    cap_max = min(int(verify_num_draft_tokens), k_lim + 1)
    if bs == 1 and tier_hint is not None:
        cap_max = min(cap_max, target_tier)
    cap = (keep + 1).clamp_(min=floor, max=cap_max).to(dtype=layout.verify_lens.dtype)
    if bs == 1 and tier_hint is not None:
        clamped = cap
    else:
        clamped = torch.minimum(layout.verify_lens, cap)
    if tp_sync is not None:
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, clamped)
    if int(tp_rank) == 0 and not _TRUNCATE_LOGGED:
        _TRUNCATE_LOGGED = True
        logger.info(
            "[xts-dspark-truncate] Pure-GPU compact truncation active (dinkelbach=%s, threshold=%.3f, tier=%d)",
            use_dink,
            thresh,
            target_tier,
        )
    return type(layout).from_verify_lens_device(
        verify_lens=clamped,
        graph_num_tokens=target_tier,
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
