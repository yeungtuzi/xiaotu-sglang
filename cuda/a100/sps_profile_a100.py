#!/usr/bin/env python3
"""Measure and PAV-smooth the DSpark compact verify SPS table on A100.

Wraps SGLang's ``sglang.benchmark.dspark_sps_profiler`` with:
  1. ``mbin_w=1`` fine-grained token bins (instead of SGLang's 64-token bins).
  2. Pool-Adjacent-Violators (PAV) non-decreasing isotonic regression on ``alpha``
     and ``theta`` so measurement noise never produces negative marginal costs.
  3. Automatic Bearer authentication read silently from ``XTS_API_KEY_FILE``
     (default ``/home/user/lvllm/gateway/upstream.key``) when profiling an
     ``--api-key`` protected server such as ``:8700``.

Workflow to collect a fresh table (requires ``SGLANG_DSPARK_ENABLE_SPS_RECORD=1``
and ``SGLANG_SIMULATE_ACC_LEN=1.0`` on a profiling instance):
  python3 a100/sps_profile_a100.py --base-url http://127.0.0.1:8700 \\
      --out a100/ds41f_a100_sps_table.json
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

DEFAULT_KEY_FILE = "/home/user/lvllm/gateway/upstream.key"
RUN_DEFAULTS = {
    "--base-url": ["http://127.0.0.1:8700"],
    "--fracs": ["0.2", "0.4", "0.6", "0.8", "1.0"],
    "--batch-size": ["1", "2", "3", "4"],
}
FIT_DEFAULTS = {"--no-plot": []}


def _isotonic_nondecreasing(mapping: dict) -> dict:
    """Pool-Adjacent-Violators non-decreasing fit preserving a 0.0 leading anchor."""
    keys = sorted(mapping)
    if len(keys) <= 1:
        return dict(mapping)
    blocks = [[float(mapping[k]), 1] for k in keys]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w
            blocks[i : i + 2] = [[avg, w]]
            if i > 0:
                i -= 1
        else:
            i += 1
    vals = []
    for avg, w in blocks:
        vals.extend([avg] * w)
    shift = vals[0] if mapping[keys[0]] == 0.0 else 0.0
    return {k: max(0.0, v - shift) for k, v in zip(keys, vals)}


def _install_requests_bearer_auth(key_file: str) -> bool:
    """Attach Bearer header silently to requests calls when a key file exists."""
    p = Path(key_file).expanduser()
    if not key_file or not p.is_file():
        return False
    token = p.read_text(encoding="utf-8").strip()
    if not token:
        return False

    import requests

    orig_request = requests.Session.request

    def authed_request(self, method, url, *args, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault("Authorization", f"Bearer {token}")
        kwargs["headers"] = headers
        return orig_request(self, method, url, *args, **kwargs)

    requests.Session.request = authed_request  # type: ignore[method-assign]
    return True


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--api-key-file",
        default=os.environ.get("XTS_API_KEY_FILE", DEFAULT_KEY_FILE),
    )
    pre.add_argument("--no-auth", action="store_true")
    known, rest = pre.parse_known_args(argv)

    if not known.no_auth and known.api_key_file:
        _install_requests_bearer_auth(known.api_key_file)

    sgl_py = Path(__file__).resolve().parents[1] / "sglang" / "python"
    if sgl_py.is_dir() and str(sgl_py) not in sys.path:
        sys.path.insert(0, str(sgl_py))

    from sglang.benchmark import dspark_sps_profiler as profiler

    orig_backfit = profiler.ols_resid_backfit

    def monotone_backfit(cells, mbin_w: int = 1):
        bias, alpha, theta, rel, stats = orig_backfit(cells, mbin_w=mbin_w)
        return (
            bias,
            _isotonic_nondecreasing(alpha),
            _isotonic_nondecreasing(theta),
            rel,
            stats,
        )

    profiler.ols_resid_backfit = monotone_backfit

    args = list(rest)
    if not args or args[0] not in ("all", "run", "fit"):
        args = ["all"] + args
    if "-h" not in args and "--help" not in args:
        added = {
            **(RUN_DEFAULTS if args[0] in ("all", "run") else {}),
            **(FIT_DEFAULTS if args[0] in ("all", "fit") else {}),
        }
        for flag, values in added.items():
            if flag not in args:
                args += [flag, *values]

    sys.argv = ["dspark_sps_profiler"] + args
    profiler.cli_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
