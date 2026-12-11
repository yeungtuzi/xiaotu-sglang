#!/usr/bin/env python3
"""Idempotently hook SGLang prefill hidden_states output to binary BF16 files when QFNMX_HS_BIN_DIR is set.

Encodes the descriptor as a pure float row [SENTINEL, rows, cols, *utf8_bytes] so it passes SGLang's
msgspec OutputHiddenStates = Optional[List[Optional[List[List[Optional[Union[float, List[float]]]]]]]]
schema cleanly with zero changes to io_struct.py.
"""

from __future__ import annotations

import pathlib
import py_compile
import shutil


_CANDIDATES = [
    pathlib.Path("/h/sgl-musa-0516/python/sglang/srt/managers/scheduler_components/batch_result_processor.py"),
    pathlib.Path("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/managers/scheduler_components/batch_result_processor.py"),
]
TARGET = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])

OLD_BLOCK = """    def _append_prefill_hidden_states(
        self,
        *,
        req: Req,
        logits_output: LogitsProcessorOutput,
        hidden_state_offset: int,
    ) -> int:
        req.hidden_states.append(
            logits_output.hidden_states[
                hidden_state_offset : (
                    hidden_state_offset := hidden_state_offset
                    + len(req.origin_input_ids)
                )
            ]
            .cpu()
            .clone()
            .tolist()
        )
        return hidden_state_offset"""

NEW_BLOCK = """    def _append_prefill_hidden_states(
        self,
        *,
        req: Req,
        logits_output: LogitsProcessorOutput,
        hidden_state_offset: int,
    ) -> int:
        hs_slice = logits_output.hidden_states[
            hidden_state_offset : (
                hidden_state_offset := hidden_state_offset
                + len(req.origin_input_ids)
            )
        ]
        bin_dir = os.environ.get("QFNMX_HS_BIN_DIR", "")
        if bin_dir:
            t_cpu = hs_slice.cpu().to(torch.bfloat16).contiguous()
            os.makedirs(bin_dir, exist_ok=True)
            safe_rid = str(req.rid).replace("/", "_")
            bin_path = os.path.join(bin_dir, f"{safe_rid}.bf16")
            t_cpu.view(torch.uint8).numpy().tofile(bin_path)
            req.hidden_states.append(
                [
                    -987654321.0,
                    float(int(t_cpu.shape[0])),
                    float(int(t_cpu.shape[1])),
                ]
                + [float(b) for b in bin_path.encode("utf-8")]
            )
        else:
            req.hidden_states.append(hs_slice.cpu().clone().tolist())
        return hidden_state_offset"""


def main() -> int:
    if not TARGET.exists():
        raise FileNotFoundError(f"Target not found: {TARGET}")
    bak = TARGET.with_name(TARGET.name + ".bak_pre_hsbin")
    if not bak.exists():
        shutil.copy2(TARGET, bak)
        print(f"[patch_hs_bin] Created backup: {bak}")
    else:
        # Always start from clean original backup so upgrading patch is idempotent
        shutil.copy2(bak, TARGET)

    src = TARGET.read_text(encoding="utf-8")
    if "-987654321.0" in src:
        print("[patch_hs_bin] Already patched v2 (idempotent no-op)")
        py_compile.compile(str(TARGET), doraise=True)
        return 0

    if OLD_BLOCK not in src:
        raise RuntimeError(f"Expected _append_prefill_hidden_states block not found in {TARGET}")

    if "\nimport os\n" not in src and not src.startswith("import os\n"):
        if "import logging\n" in src:
            src = src.replace("import logging\n", "import logging\nimport os\n", 1)
        else:
            src = "import os\n" + src

    src = src.replace(OLD_BLOCK, NEW_BLOCK, 1)
    TARGET.write_text(src, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print(f"[patch_hs_bin] Patched (float-sentinel v2) and compiled {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
