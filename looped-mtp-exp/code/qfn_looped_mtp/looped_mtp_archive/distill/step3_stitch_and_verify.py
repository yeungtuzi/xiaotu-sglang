#!/usr/bin/env python3
"""Stage 3: Stitch trained BF16 Looped MTP checkpoint and verify end-to-end on MTT S5000.

Preserves a clean backup of original L5 weights, writes a SGLang-compatible
checkpoint directory (including untouched QSA indexer weights + config.json),
verifies BF16 dtype & finiteness, auto-launches TP=2 SGLang on GPUs 0-1, runs
ruler.py correctness (C1/C2/C3 == 0.0) + apples-to-apples benchmark vs L0/L1/L5,
and cleans up GPU processes safely.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def stitch_checkpoint(
    trained_ckpt: pathlib.Path,
    orig_mtp_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Merge trained Looped MTP tensors with original QSA indexer tensors & config."""
    backup_dir = orig_mtp_dir.with_name(orig_mtp_dir.name + ".bak_orig")
    if not backup_dir.exists():
        shutil.copytree(orig_mtp_dir, backup_dir)
        print(f"[step3] Created original L5 backup: {backup_dir}", flush=True)

    stitched: dict[str, torch.Tensor] = {}
    with safe_open(str(trained_ckpt), framework="pt", device="cpu") as ft:
        for k in ft.keys():
            t = ft.get_tensor(k)
            if t.is_floating_point():
                if not torch.isfinite(t).all():
                    raise RuntimeError(f"Non-finite values in trained tensor {k}")
                t = t.to(torch.bfloat16)
            stitched[k] = t.contiguous()

    # Ensure every original tensor exists (fill untouched keys like .indexer.* if omitted)
    orig_st = orig_mtp_dir / "model.safetensors"
    orig_count = 0
    new_keys = []
    with safe_open(str(orig_st), framework="pt", device="cpu") as fo:
        orig_keys = set(fo.keys())
        orig_count = len(orig_keys)
        for k in orig_keys:
            if k not in stitched:
                stitched[k] = fo.get_tensor(k).contiguous()
        for k in sorted(stitched):
            if k not in orig_keys:
                new_keys.append(k)

    if orig_mtp_dir.resolve() == out_dir.resolve():
        tmp_st = out_dir / "model.safetensors.tmp"
        save_file(stitched, str(tmp_st))
        shutil.move(str(tmp_st), str(out_dir / "model.safetensors"))
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(stitched, str(out_dir / "model.safetensors"))
        shutil.copy2(orig_mtp_dir / "config.json", out_dir / "config.json")
    try:
        os.chmod(str(out_dir / "model.safetensors"), 0o644)
    except OSError:
        pass

    total_bytes = sum(t.numel() * t.element_size() for t in stitched.values())
    summary = {
        "out_dir": str(out_dir),
        "orig_tensors": orig_count,
        "stitched_tensors": len(stitched),
        "added_phase2_keys": new_keys,
        "total_gib": round(total_bytes / (1024**3), 3),
    }
    print(f"[step3] Stitched checkpoint: {json.dumps(summary)}", flush=True)
    return summary


def _get_ancestor_pids(start_pid: int | None = None) -> set[int]:
    """Walk /proc/<pid>/stat up to PID 1 so cleanup never kills self or parent shells."""
    protected: set[int] = set()
    cur = os.getpid() if start_pid is None else int(start_pid)
    while cur > 1 and cur not in protected:
        protected.add(cur)
        try:
            st = open(f"/proc/{cur}/stat", encoding="utf-8", errors="ignore").read()
            rp = st.rfind(")")
            if rp < 0:
                break
            fields = st[rp + 2 :].split()
            if len(fields) < 2:
                break
            ppid = int(fields[1])
        except Exception:
            break
        cur = ppid
    return protected


def _is_target_sglang_cmd(cmd: str, port: int) -> bool:
    """Match only SGLang launcher/worker processes, never verification wrapper commands."""
    is_sglang_main = ("sglang.launch_server" in cmd) and (f"--port {port}" in cmd)
    is_sglang_worker = cmd.startswith("sglang::scheduler") or cmd.startswith("sglang::detokenizer")
    is_launch_script = "bash /h/looped_mtp/launch_tp2_exp.sh" in cmd
    return is_sglang_main or is_sglang_worker or is_launch_script


def stop_tp2_server(port: int) -> None:
    protected_pids = _get_ancestor_pids()
    pids: list[int] = []
    for sp in glob.glob("/proc/[0-9]*/stat"):
        try:
            st = open(sp, encoding="utf-8", errors="ignore").read()
            rp = st.rfind(")")
            if rp >= 0 and st[rp + 2 : rp + 3] == "Z":
                continue
            pid = int(sp.split("/")[2])
            if pid in protected_pids:
                continue
            cmd = (
                open(f"/proc/{pid}/cmdline", "rb")
                .read()
                .replace(b"\x00", b" ")
                .decode("utf-8", "ignore")
            )
        except Exception:
            continue
        if _is_target_sglang_cmd(cmd, port):
            pids.append(pid)
    if pids:
        print(f"[step3] Stopping server PIDs on GPUs 0,1: {sorted(pids)}", flush=True)
        for pid in sorted(pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError as exc:
                print(f"[step3] WARN kill({pid}): {exc}", flush=True)
        time.sleep(6)


def wait_server_healthy(port: int, log_path: pathlib.Path, timeout_s: int = 360) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
    raise RuntimeError(f"Server on port {port} timed out! Tail:\n{tail}")


def _extract_summary_table(
    new_e2e_path: pathlib.Path,
    new_prof_path: pathlib.Path,
    ref_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    def _load(name: str, e2e_file: str, prof_file: str) -> dict[str, Any] | None:
        ep = ref_dir / e2e_file if not pathlib.Path(e2e_file).is_absolute() else pathlib.Path(e2e_file)
        pp = ref_dir / prof_file if not pathlib.Path(prof_file).is_absolute() else pathlib.Path(prof_file)
        if not ep.exists() or not pp.exists():
            return None
        ed = json.loads(ep.read_text())
        pd = json.loads(pp.read_text())
        rows = {}
        for cell in ed.get("cells", []):
            if abs(float(cell.get("temperature", 0.0))) < 1e-6 and int(cell["bs"]) in (1, 8):
                rows[f"bs{cell['bs']}_gamma"] = cell["mean_accept_len"]
                rows[f"bs{cell['bs']}_tps"] = cell["agg_decode_tps"]
                rows[f"bs{cell['bs']}_graph_pct"] = cell.get("log_audit", {}).get("musa_graph_true_pct")
                rows[f"bs{cell['bs']}_errs"] = cell.get("log_audit", {}).get("error_lines_count")
        for pr in pd.get("rows", []):
            if int(pr["bs"]) in (1, 8):
                rows[f"bs{pr['bs']}_T_draft1"] = pr.get("T_draft_single_ms")
                rows[f"bs{pr['bs']}_T_tot"] = pr.get("T_tot_ms")
        rows["name"] = name
        return rows

    table = []
    for item in (
        _load("L0 (R=1 Baseline)", "res_loop_k3_r1.json", "res_loop_k3_r1_prof.json"),
        _load("L1 (R=2 Static 0.05)", "res_loop_k3_r2_dense.json", "res_loop_k3_r2_dense_prof.json"),
        _load(
            "L5 (R=2 Static BF16)",
            "res_loop_k3_r2_dense_bf16mtp.json",
            "res_loop_k3_r2_dense_bf16mtp_prof.json",
        ),
        _load("Phase2 Trained Stitched", str(new_e2e_path), str(new_prof_path)),
    ):
        if item is not None:
            table.append(item)
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained-ckpt", type=pathlib.Path, required=True)
    ap.add_argument(
        "--orig-mtp-dir", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/qfn_mtp_bf16")
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/qfn_mtp_bf16_phase2")
    )
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--spec-steps", type=int, default=3)
    ap.add_argument("--loop-steps", type=int, default=2)
    ap.add_argument(
        "--loop-mode",
        choices=["dense_shared", "ffn", "full", "dual_full", "dense_heavy_attn", "dense_heavy_ffn"],
        default="dense_shared",
    )
    ap.add_argument("--gate-type", choices=["static", "dynamic_sb"], default="dynamic_sb")
    ap.add_argument("--use-self-query", action="store_true")
    ap.add_argument("--self-query-rank", type=int, default=640)
    ap.add_argument("--mix-mode", choices=["hidden", "logits", "probs"], default="hidden")
    ap.add_argument("--halt-bias-init", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--bs", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--disable-loop-extend", action="store_true")
    ap.add_argument("--loop-active-steps", type=str, default=None)
    ap.add_argument("--round-ffn-size", type=int, default=None)
    ap.add_argument("--round-ffn-layers", type=int, default=None)
    ap.add_argument("--round-attn-lora-rank", type=int, default=None)
    ap.add_argument("--out-tag", type=str, default=None)
    ap.add_argument("--skip-stitch", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument(
        "--results-dir", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/results")
    )
    args = ap.parse_args()

    if args.skip_stitch:
        cfg_file = args.out_dir / "config.json"
        w_file = args.out_dir / "model.safetensors"
        if not (cfg_file.exists() and w_file.exists()):
            raise FileNotFoundError(
                f"--skip-stitch requires config.json and model.safetensors in {args.out_dir}"
            )
        stitch_info = {
            "out_dir": str(args.out_dir),
            "skipped_stitch": True,
            "total_gib": round(w_file.stat().st_size / (1024**3), 3),
        }
    else:
        stitch_info = stitch_checkpoint(args.trained_ckpt, args.orig_mtp_dir, args.out_dir)
    if args.skip_verify:
        return 0

    stop_tp2_server(args.port)
    tag = args.out_tag if args.out_tag else args.out_dir.name
    srv_log = pathlib.Path(f"/h/looped_mtp/verify_{tag}.log")
    e2e_json = args.results_dir / f"verify_{tag}_e2e.json"
    prof_json = args.results_dir / f"verify_{tag}_prof.json"
    srv_log.unlink(missing_ok=True)
    e2e_json.unlink(missing_ok=True)
    prof_json.unlink(missing_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "PORT": str(args.port),
            "SPEC_STEPS": str(args.spec_steps),
            "SPEC_DRAFT_TOKENS": str(args.spec_steps + 1),
            "DRAFT_MODEL_PATH": str(args.out_dir),
            "QFNMX_MTP_TIMER": "1",
            "MTP_LOOP_STEPS": str(args.loop_steps),
            "MTP_LOOP_MODE": args.loop_mode,
            "MTP_LOOP_GATE_TYPE": args.gate_type,
            "MTP_USE_SELF_QUERY": "1" if args.use_self_query else "0",
            "MTP_SELF_QUERY_RANK": str(args.self_query_rank),
            "MTP_LOOP_MIX_MODE": args.mix_mode,
            "MTP_HALT_BIAS_INIT": str(args.halt_bias_init),
            "MTP_LOOP_EXTEND": "0" if args.disable_loop_extend else "1",
            "LOG_FILE": str(srv_log),
        }
    )
    if args.loop_active_steps is not None:
        env["MTP_LOOP_ACTIVE_STEPS"] = str(args.loop_active_steps)
    if args.round_ffn_size is not None:
        env["MTP_ROUND_FFN_SIZE"] = str(args.round_ffn_size)
    if args.round_ffn_layers is not None:
        env["MTP_ROUND_FFN_LAYERS"] = str(args.round_ffn_layers)
    if args.round_attn_lora_rank is not None:
        env["MTP_ROUND_ATTN_LORA_RANK"] = str(args.round_attn_lora_rank)

    proc = subprocess.Popen(["bash", "/h/looped_mtp/launch_tp2_exp.sh"], env=env)
    try:
        wait_server_healthy(args.port, srv_log)
        print("[step3] Server healthy; running ruler.py...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "/h/ruler.py",
                "--ids",
                "/h/probe/ids_src.json",
                "--len",
                "51",
                "60",
                "--port",
                str(args.port),
            ],
            check=True,
        )

        bs_strs = [str(b) for b in args.bs]
        subprocess.run(
            [
                sys.executable,
                "-u",
                "/h/looped_mtp/bench_p1_baseline.py",
                "--port",
                str(args.port),
                "--prompts",
                "/h/looped_mtp/prompts_p1.json",
                "--bs",
                *bs_strs,
                "--temps",
                "0.0",
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--spec-steps",
                str(args.spec_steps),
                "--mode",
                "e2e",
                "--server-log",
                str(srv_log),
                "--out",
                str(e2e_json),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "/h/looped_mtp/bench_p1_baseline.py",
                "--port",
                str(args.port),
                "--prompts",
                "/h/looped_mtp/prompts_p1.json",
                "--bs",
                *bs_strs,
                "--temps",
                "0.0",
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--spec-steps",
                str(args.spec_steps),
                "--mode",
                "profile",
                "--server-log",
                str(srv_log),
                "--e2e-results",
                str(e2e_json),
                "--out",
                str(prof_json),
            ],
            check=True,
        )
    finally:
        stop_tp2_server(args.port)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    table = _extract_summary_table(e2e_json, prof_json, args.results_dir)
    print("\n=== STEP 3 VERIFICATION COMPARISON (TP=2, K=3, temp=0.0) ===", flush=True)
    for r in table:
        print(json.dumps(r), flush=True)
    out_summary = args.results_dir / f"verify_{tag}_summary.json"
    out_summary.write_text(
        json.dumps({"stitch": stitch_info, "comparison": table}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
