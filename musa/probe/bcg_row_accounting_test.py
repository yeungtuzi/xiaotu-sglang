#!/usr/bin/env python3
"""Unit test for the BCG token-row accounting used by DSPARK target-verify.

Runs *inside* the ``sgl52run`` container (CPU tensors only, no GPU work, no
service required)::

    docker exec sgl52run python3.10 /h/probe/bcg_row_accounting_test.py

Background (2026-11-30): a spec target-verify body returns ``bs * width`` token
rows (``width`` = gamma + 1) in a ``LogitsProcessorOutput`` dataclass, but the
breakable-graph key counts *requests*. ``_output_rows`` used to fall back to
``cap`` (= request count), so capture copied one row and replay handed the
verify path a single-row logits tensor:

    ValueError: next_token_logits row count mismatch ... Expected 6, got 1.

The fix derives the row count from the dataclass fields (largest row-major
field, because verify fills both ``next_token_logits`` and ``hidden_states``
while a draft graph may fill only the hidden states) and sizes the shared
output buffer for the widest captured shape (``max(capture_bs) * width``).

Exit code 0 = all cases pass.
"""

import dataclasses
import sys
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend as BCG,
)

VOCAB, HIDDEN = 129280, 5120


@dataclasses.dataclass
class LogitsOut:
    """Subset of LogitsProcessorOutput that matters for row accounting."""

    next_token_logits: torch.Tensor = None
    hidden_states: torch.Tensor = None
    logits: torch.Tensor = None


def make_backend(capacity=None):
    runner = SimpleNamespace(
        cuda_graph_output_rows=lambda _o: None,
        cuda_graph_output_capacity_rows=lambda _o: capacity,
        capture_bs=[1, 2, 4],
        captured_req_width=6,
    )
    backend = SimpleNamespace(_cuda_graph_runner=runner)
    backend._output_rows = lambda out, cap: BCG._output_rows(backend, out, cap)
    return backend


def capacity_rows(size, width, capture_bs):
    """Mirror of the allocation arithmetic in BCG.capture_one."""
    rows = size
    if width > 1:
        rows = max(rows, max(capture_bs) * width)
    return rows


def main() -> int:
    backend = make_backend()
    cases = [
        # name, output, cap (graph key = request count), expected rows
        ("verify bs=1 gamma=5", LogitsOut(torch.empty(6, VOCAB)), 1, 6),
        ("verify bs=2", LogitsOut(torch.empty(12, VOCAB)), 2, 12),
        ("verify bs=4", LogitsOut(torch.empty(24, VOCAB)), 4, 24),
        ("plain decode bs=1", LogitsOut(torch.empty(1, VOCAB)), 1, 1),
        ("draft graph bs=1", LogitsOut(torch.empty(5, VOCAB)), 1, 5),
        (
            "draft: 1-row logits + 5-row hidden",
            LogitsOut(torch.empty(1, VOCAB), torch.empty(5, HIDDEN)),
            1,
            5,
        ),
        ("hidden only", LogitsOut(None, torch.empty(4, HIDDEN)), 1, 4),
        ("tensor output clamps to cap", torch.empty(6, 8), 2, 2),
        (
            "tuple output takes min (cap-clamped)",
            (torch.empty(6, 8), torch.empty(2, 4)),
            1,
            1,
        ),
    ]
    failed = 0
    for name, out, cap, want in cases:
        got = BCG._output_rows(backend, out, cap)
        ok = got == want
        failed += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: got={got} want={want}")

    cap_cases = [
        ("verify width=6, bs<=4 -> 24 rows", capacity_rows(1, 6, [1, 2, 4]), 24),
        ("plain decode width=1 -> request rows", capacity_rows(4, 1, [1, 2, 4]), 4),
        ("explicit capacity is not shrunk", capacity_rows(24, 6, [1, 4]), 24),
    ]
    for name, got, want in cap_cases:
        ok = got == want
        failed += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: got={got} want={want}")

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
