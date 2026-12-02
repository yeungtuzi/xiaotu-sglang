#!/usr/bin/env python3
"""Unit test for the replay-time tc_piecewise context resolver (MUSA DSPARK).

Runs inside ``sgl52run`` (CPU only, no service)::

    docker exec sgl52run python3.10 /h/probe/replay_ctx_resolver_test.py

Why this exists: the eager breaks re-executed by a breakable graph replay run
outside the captured forward and read ``get_tc_piecewise_forward_context()``.
The context bundle must be built from the *right* layer list:

* target: ``DeepseekV4ForCausalLM.model.layers`` (blocks nested under ``.model``)
* draft:  ``DeepseekV4ForCausalLMDSpark.stages`` (no ``.model`` at all)

Resolving only ``model.model`` produced
``AttributeError: 'DeepseekV4ForCausalLMDSpark' object has no attribute 'layers'``
on the first draft replay (dec19, 2026-11-30).
"""

import sys

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    _xts_resolve_layers_owner,
)


class FakeAttn:
    pass


class FakeMoe:
    pass


class TargetLayer:
    def __init__(self):
        self.self_attn = FakeAttn()
        self.mlp = FakeMoe()


class TargetStack:
    def __init__(self):
        self.layers = [TargetLayer() for _ in range(3)]


class TargetWrapper:
    def __init__(self):
        self.model = TargetStack()


class DraftStage:
    def __init__(self):
        self.attn = FakeAttn()
        self.mlp = FakeMoe()


class DraftModel:
    """Mirrors DeepseekV4ForCausalLMDSpark: blocks in .stages, no .model/.layers."""

    def __init__(self):
        self.stages = [DraftStage() for _ in range(2)]


def main() -> int:
    failed = 0

    wrapper = TargetWrapper()
    owner = _xts_resolve_layers_owner(wrapper)
    ok = owner is wrapper.model
    failed += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] target unwraps .model -> stack: {ok}")

    draft = DraftModel()
    owner = _xts_resolve_layers_owner(draft)
    ok = owner is not None and owner.layers is draft.stages
    failed += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] draft resolves .stages as layers: {ok}")

    ok = _xts_resolve_layers_owner(None) is None
    failed += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] None model -> None owner: {ok}")

    # a model that is already a stack keeps working
    stack = TargetStack()
    ok = _xts_resolve_layers_owner(stack) is stack
    failed += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] plain stack resolves to itself: {ok}")

    # no .layers/.stages/.model anywhere -> None (caller falls back to nullcontext)
    class Opaque:
        pass

    ok = _xts_resolve_layers_owner(Opaque()) is None
    failed += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] opaque model -> None: {ok}")

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
