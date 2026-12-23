#!/usr/bin/env python3
"""Unit test: ``LayerHotPool._load_slot`` must drain the shared staging first.

This is the dec11 async-DMA-race fix (recorded in ``DECODE_HOT_EXPERTS_PLAN``
§1): the pool copies each expert through *shared* pinned staging buffers and then
runs an async H2D + Triton unpack on a side stream. A second ``_load_slot`` that
starts writing those same staging buffers before the previous stream work has
drained corrupts the expert that is still being unpacked (dec11 produced a
looping ``' a city in the world...'``).

The test replaces the device state, the stream, and the unpack kernel with
recorders, then asserts the call order:

    stream.synchronize()  <  staging copy_  <  H2D  <  unpack kernel

Run inside the container (imports the deployed module; no GPU work):

    python3 probe/hot_pool_dma_order_test.py
"""

from __future__ import annotations

import contextlib
import pathlib
import sys

import torch

for _p in (str(pathlib.Path(__file__).resolve().parent.parent), "/h", "/h/sglang-qsa/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # repo layout
    from tools import hot_expert_pool as hp
except ImportError:  # container layout
    from sglang.srt.layers.moe import hot_expert_pool as hp

E, H, I = 4, 64, 32
ORDER: list[str] = []


class FakeStream:
    def synchronize(self):
        ORDER.append("sync")

    def wait_stream(self, _other):
        ORDER.append("wait_stream")


class RecTensor(torch.Tensor):
    """Real tensor that records ``copy_`` calls, so ordering can be asserted."""

    @staticmethod
    def make(shape, dtype, name):
        t = torch.zeros(shape, dtype=dtype).as_subclass(RecTensor)
        t._rec_name = name
        return t

    def copy_(self, src, non_blocking=False):  # noqa: FBT002 - mirrors torch
        ORDER.append(f"copy:{self._rec_name}")
        return super().copy_(src, non_blocking=non_blocking)


class FakeKernel:
    def __getitem__(self, _grid):
        def call(*_a, **_k):
            ORDER.append("unpack")
        return call


def fake_state(_device, _h, _i, **_k):
    u8 = torch.uint8
    return {
        "stream": FakeStream(),
        "lut_fp8_u8": torch.zeros(256, dtype=u8),
        "stage_w13_cpu": RecTensor.make((2 * I, H // 2), u8, "stage_w13_cpu"),
        "stage_w2_cpu": RecTensor.make((H, I // 2), u8, "stage_w2_cpu"),
        "stage_s13_cpu": RecTensor.make((2 * I, H // 32), u8, "stage_s13_cpu"),
        "stage_s2_cpu": RecTensor.make((H, I // 32), u8, "stage_s2_cpu"),
        "stage_w13_gpu": RecTensor.make((2 * I, H // 2), u8, "stage_w13_gpu"),
        "stage_w2_gpu": RecTensor.make((H, I // 2), u8, "stage_w2_gpu"),
    }


def main() -> int:
    hp._get_dev_state = fake_state
    hp._unpack_mxfp4_to_fp8_kernel = FakeKernel()
    # device tensors live on CPU in this test; the pool's own copies are recorded
    # by RecordingTensor, so patching torch's stream context is enough.
    hp.torch.musa.stream = lambda _stream: contextlib.nullcontext()

    pool = hp.LayerHotPool(
        layer_id=0,
        num_experts=E,
        num_slots=2,
        H=H,
        I=I,
        device=torch.device("cpu"),
        w13_cpu=torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8),
        w2_cpu=torch.zeros((E, H, I // 2), dtype=torch.uint8),
        s13_u8_cpu=torch.zeros((E, 2 * I, H // 32), dtype=torch.uint8),
        s2_u8_cpu=torch.zeros((E, H, I // 32), dtype=torch.uint8),
        seed_experts=[1, 2],
    )

    print("recorded order:", ORDER)

    failed = 0

    def check(name, cond, detail=""):
        nonlocal failed
        failed += not cond
        print(f"[{'OK ' if cond else 'FAIL'}] {name}{'' if cond else f' :: {detail}'}")

    # Two seed loads => two syncs, each ahead of its own staging writes.
    check("one sync per slot load", ORDER.count("sync") == 2, ORDER)
    first_sync = ORDER.index("sync")
    first_copy = ORDER.index("copy:stage_w13_cpu")
    check("first sync precedes the first staging copy", first_sync < first_copy, ORDER)

    # Between consecutive loads, a sync must sit between the previous unpack and
    # the next staging write (that is exactly the race guard).
    second_sync = [i for i, op in enumerate(ORDER) if op == "sync"][1]
    first_unpack = ORDER.index("unpack")
    second_copy = ORDER.index("copy:stage_w13_cpu", first_copy + 1)
    check(
        "sync sits between the previous unpack and the next staging write",
        first_unpack < second_sync < second_copy,
        ORDER,
    )
    check("H2D precedes the unpack kernel", ORDER.index("copy:stage_w13_gpu") < first_unpack, ORDER)
    check("both slots loaded", pool.used_slots == 2 and pool.seeded == 2, pool.used_slots)

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
