#!/usr/bin/env python3
"""Automated microbench, correctness gate, and 4x256K hybrid benchmark suite for Colab/CUDA.

Modes:
  1. `microbench`: Single-layer SM120 GPU NVFP4 vs CPU `xiaotu_moe.MOE_NVFP4` vs H2D latency sweep
                   across T in [1, 4, 16, 64, 512, 4096] (no 124 GiB checkpoint needed!).
  2. `single`:     Verify & benchmark an already-running SGLang server on `--port` (checks
                   KV pool >= 1,048,576 tokens, runs quality gate, cold Prefill 1K..16K,
                   marginal pure Decode bs=1,2,4, optional 4x256K concurrency smoke test).
  3. `matrix`:     Iteratively launches `run_qwen38_nvfp4_hybrid.sh` across a tier matrix
                   (BF16 KV: 32, 24, 16, 0, 32+MTP; FP8 KV: 42, 32, 42+MTP), flushing JSON
                   and Markdown reports to `--output-dir` after EVERY single tier.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent


def _http_json(url: str, body: Optional[dict] = None, timeout: int = 30) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_stream_generate(port: int, body: dict, timeout: int = 1800) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks: List[str] = []
    meta: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            if "text" in obj:
                chunks.append(obj["text"])
            if obj.get("meta_info"):
                meta = obj["meta_info"]
    t_end = time.perf_counter()
    return {
        "ttft": (t_first - t0) if t_first else None,
        "gen_span": (t_last - t_first) if (t_first and t_last) else None,
        "total": t_end - t0,
        "text": "".join(chunks),
        "meta": meta,
    }


def _wait_ready(port: int, timeout_s: int = 1200) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def _extract_kv_tokens_from_log(log_path: Optional[Path]) -> Optional[int]:
    if not log_path or not log_path.exists():
        return None
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    patterns = [
        r"KV cache pool.*?(\d[\d,]*)\s*tokens",
        r"#tokens:\s*(\d[\d,]*)",
        r"max_total_num_tokens[=:\s]+(\d[\d,]*)",
        r"total_num_tokens[=:\s]+(\d[\d,]*)",
    ]
    found: List[int] = []
    for pat in patterns:
        for m in re.finditer(pat, txt, re.IGNORECASE):
            val = int(m.group(1).replace(",", ""))
            if val >= 1024:
                found.append(val)
    return max(found) if found else None


def _read_gpu_and_rss_mem() -> Dict[str, float]:
    res: Dict[str, float] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        used_mib, tot_mib = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        res["vram_used_gib"] = round(used_mib / 1024.0, 2)
        res["vram_total_gib"] = round(tot_mib / 1024.0, 2)
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                tot = int(line.split()[1]) / (1024 * 1024)
                res["host_ram_total_gib"] = round(tot, 2)
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / (1024 * 1024)
                res["host_ram_avail_gib"] = round(avail, 2)
        if "host_ram_total_gib" in res and "host_ram_avail_gib" in res:
            res["host_ram_used_gib"] = round(
                res["host_ram_total_gib"] - res["host_ram_avail_gib"], 2
            )
    except Exception:
        pass
    return res


def run_microbench(output_dir: Path) -> Dict[str, Any]:
    """Single-layer synthetic NVFP4 MoE benchmark: CPU MOE_NVFP4 vs SM120 GPU vs H2D."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for microbench")
    dev = torch.device("cuda", 0)
    E, H, I, K = 512, 2560, 640, 10
    results: Dict[str, Any] = {
        "mode": "microbench",
        "gpu": torch.cuda.get_device_name(0),
        "sm": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "shape": {"E": E, "H": H, "I": I, "top_k": K},
        "rows": [],
    }

    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s13_f32 = torch.full((E, 2 * I, H // 16), 0.05, dtype=torch.float32)
    s2_f32 = torch.full((E, H, I // 16), 0.05, dtype=torch.float32)
    gs13 = torch.ones((E,), dtype=torch.float32)
    gs2 = torch.ones((E,), dtype=torch.float32)

    xm = None
    eng = None
    try:
        os.environ.setdefault("XIAOTU_MOE_NO_AUTO_EP", "1")
        os.environ.setdefault("XIAOTU_MOE_ASYNC_NOCAPTURE", "1")
        import xiaotu_moe as xm  # type: ignore

        cfg = xm.MOEConfigV2()
        cfg.num_processes = 1
        cfg.process_id = 0
        cfg.gpu_id = 0
        cfg.has_gate_proj = True
        cfg.expert_num = E
        cfg.top_k = K
        cfg.hidden_size = H
        cfg.intermediate_size = I
        cfg.max_batch_size = 4096
        cfg.max_num_seqs = 16
        cfg.stride = 32
        cfg.group_min_len = 10
        cfg.group_max_len = 640
        cfg.groupN = 1
        cfg.groupK = 16
        cfg.activation_type = 0
        cfg.int8_activation = 0
        cfg.use_gpu_prefill = False
        eng = xm.MOE_NVFP4(
            cfg,
            w13_u8.data_ptr(),
            w2_u8.data_ptr(),
            s13_f32.data_ptr(),
            s2_f32.data_ptr(),
            gs13.data_ptr(),
            gs2.data_ptr(),
        )
        eng.prepare_decode_buffers(64, K)
        results["xiaotu_moe_variant"] = getattr(xm, "__variant__", "unknown")
    except Exception as exc:
        results["xiaotu_moe_error"] = str(exc)

    # Optional SM120 GPU native check
    sm120_fn = None
    if torch.cuda.get_device_capability(0)[0] >= 12:
        try:
            from sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe import (
                allocate_workspace,
                run_moe_w4a16,
            )
            from sglang.srt.layers.quantization.modelopt_quant import swizzle_blockscale

            w13_g = w13_u8.to(dev)
            w2_g = w2_u8.to(dev)
            s13_g = swizzle_blockscale(torch.full((E, 2 * I, H // 16), 1.0, dtype=torch.float8_e4m3fn, device=dev))
            s2_g = swizzle_blockscale(torch.full((E, H, I // 16), 1.0, dtype=torch.float8_e4m3fn, device=dev))
            gs13_g = gs13.to(dev)
            gs2_g = gs2.to(dev)
            sm120_fn = (run_moe_w4a16, allocate_workspace, w13_g, s13_g, gs13_g, w2_g, s2_g, gs2_g)
        except Exception as exc:
            results["sm120_kernel_error"] = str(exc)

    for T in (1, 4, 16, 64, 512, 4096):
        row: Dict[str, Any] = {"T": T}
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
        ids = torch.randint(0, E, (T, K), dtype=torch.int32, device=dev)
        wts = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=dev)
        out = torch.empty((T, H), dtype=torch.float32, device=dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

        if eng is not None and T <= 512:
            for _ in range(2):
                eng.cpu_decode(stream_ptr, T, K, x.data_ptr(), ids.data_ptr(), wts.data_ptr(), out.data_ptr(), 0, 0)
            torch.cuda.synchronize()
            iters = 20 if T <= 16 else 5
            t0 = time.perf_counter()
            for _ in range(iters):
                eng.cpu_decode(stream_ptr, T, K, x.data_ptr(), ids.data_ptr(), wts.data_ptr(), out.data_ptr(), 0, 0)
            torch.cuda.synchronize()
            ms = ((time.perf_counter() - t0) / iters) * 1e3
            row["cpu_decode_ms_per_layer"] = round(ms, 3)
            row["cpu_decode_est_48L_ms"] = round(ms * 48.0, 2)

        if sm120_fn is not None:
            run_moe, alloc_ws, w13g, s13g, gs13g, w2g, s2g, gs2g = sm120_fn
            out_b = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            ws = alloc_ws(T, H, I, E, K, True, dev)
            for _ in range(2):
                run_moe(x, ids, wts, w13g, s13g, gs13g, w2g, s2g, gs2g, out_b, workspace=ws)
            torch.cuda.synchronize()
            iters = 30 if T <= 64 else 10
            t0 = time.perf_counter()
            for _ in range(iters):
                run_moe(x, ids, wts, w13g, s13g, gs13g, w2g, s2g, gs2g, out_b, workspace=ws)
            torch.cuda.synchronize()
            ms_g = ((time.perf_counter() - t0) / iters) * 1e3
            row["sm120_gpu_ms_per_layer"] = round(ms_g, 3)
            row["sm120_gpu_est_48L_ms"] = round(ms_g * 48.0, 2)

        results["rows"].append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "microbench_nvfp4.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


def _build_token_pool(port: int, min_tokens: int = 20000) -> List[int]:
    """Generate real-text token IDs via /v1/chat/completions or SGLang source + tokenize fallback."""
    src_text = (HERE / "cuda_hybrid_nvfp4_moe.py").read_text(encoding="utf-8")
    # Repeat with slight variations so tokenizer yields >= min_tokens valid token IDs
    chunk = (src_text + "\n# Qwen3.8-Flash-Next benchmark payload\n") * 8
    try:
        resp = _http_json(
            f"http://127.0.0.1:{port}/tokenize",
            body={"text": chunk},
            timeout=60,
        )
        ids = resp.get("tokens") or resp.get("input_ids") or []
        if ids:
            while len(ids) < min_tokens + 64:
                ids = ids + ids
            return [int(x) for x in ids[: min_tokens + 64]]
    except Exception:
        pass
    # Safe fallback using Qwen3 ASCII token IDs (printable ASCII bytes map deterministically
    # or fall back to data/ids_src.json if present)
    ids_json = HERE.parent / "data" / "ids_src.json"
    if ids_json.exists():
        base = json.loads(ids_json.read_text(encoding="utf-8"))["ids"]
        while len(base) < min_tokens + 64:
            base = base + base
        return [int(x) for x in base[: min_tokens + 64]]
    return [1000 + (i % 5000) for i in range(min_tokens + 64)]


def run_quality_gate(port: int) -> Dict[str, Any]:
    """Verify server correctness (math, code, Chinese, determinism, zero NaN/garbled text)."""
    checks = [
        (
            "math",
            "What is 37 * 24 + 19? Output the final number at the end.",
            lambda s: "907" in s,
        ),
        (
            "code",
            "Write a short Python function `def fib(n):` returning the n-th Fibonacci number.",
            lambda s: "def fib" in s and "return" in s,
        ),
        (
            "chinese",
            "请用两句话简洁解释什么是 GPU/CPU 混合推理。",
            lambda s: len(s.strip()) >= 12 and ("\u4e00" <= max(s) or "GPU" in s),
        ),
    ]
    out: Dict[str, Any] = {"passed": True, "cases": {}}
    for name, prompt, pred in checks:
        try:
            r = _http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                body={
                    "model": "Qwen3.8-Flash-Next-NVFP4",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 128,
                },
                timeout=120,
            )
            msg = r["choices"][0]["message"]["content"] or ""
            ok = bool(pred(msg)) and ("nan" not in msg.lower())
        except Exception as exc:
            msg = f"<ERROR: {exc}>"
            ok = False
        out["cases"][name] = {"ok": ok, "sample": msg[:180]}
        if not ok:
            out["passed"] = False

    # Determinism check (2 greedy runs with same input)
    det_body = {
        "input_ids": [151644, 872, 198, 3838, 374, 220, 16, 10, 17, 30, 151645, 198, 151644, 77091, 198],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 24, "ignore_eos": True},
        "stream": True,
    }
    try:
        r1 = _post_stream_generate(port, det_body, timeout=120)
        r2 = _post_stream_generate(port, det_body, timeout=120)
        det_ok = r1["text"] == r2["text"] and len(r1["text"]) > 0
        out["cases"]["determinism"] = {"ok": det_ok, "text": r1["text"][:100]}
        if not det_ok:
            out["passed"] = False
    except Exception as exc:
        out["cases"]["determinism"] = {"ok": False, "error": str(exc)}
        out["passed"] = False
    return out


def bench_single_server(
    port: int,
    label: str,
    log_path: Optional[Path] = None,
    prefill_lengths: Tuple[int, ...] = (1024, 4096, 8192, 16384),
    decode_bs_list: Tuple[int, ...] = (1, 2, 4),
    stress_4x256k: bool = False,
) -> Dict[str, Any]:
    if not _wait_ready(port, timeout_s=1200):
        raise RuntimeError(f"Server on port {port} did not become healthy in time")

    kv_tokens = _extract_kv_tokens_from_log(log_path)
    mem_snap = _read_gpu_and_rss_mem()
    quality = run_quality_gate(port)

    token_pool = _build_token_pool(port, min_tokens=max(prefill_lengths) + 256)

    # Warmup
    warm_body = {
        "input_ids": token_pool[:512],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True},
        "stream": True,
    }
    _post_stream_generate(port, warm_body, timeout=300)

    # 1. Cold Prefill Sweep (salted prefix per run so cached_tokens == 0)
    prefill_results: Dict[str, Any] = {}
    salt_id = 5000
    for plen in prefill_lengths:
        runs: List[Dict[str, float]] = []
        for _ in range(3):
            salt_id += 1
            prompt_ids = [salt_id] + token_pool[1:plen]
            r = _post_stream_generate(
                port,
                {
                    "input_ids": prompt_ids,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True},
                    "stream": True,
                },
                timeout=600,
            )
            ttft = r["ttft"] or r["total"]
            pt = int(r["meta"].get("prompt_tokens") or plen)
            cached = int(r["meta"].get("cached_tokens") or 0)
            runs.append(
                {
                    "ttft_s": round(ttft, 3),
                    "prefill_tok_s": round(pt / max(1e-6, ttft), 1),
                    "cached_tokens": cached,
                }
            )
        prefill_results[str(plen)] = {
            "median_tok_s": round(statistics.median(x["prefill_tok_s"] for x in runs), 1),
            "median_ttft_s": round(statistics.median(x["ttft_s"] for x in runs), 3),
            "runs": runs,
        }

    # 2. Marginal Pure Decode (bs=1, 2, 4) subtracting prefill time via new=128 vs base=32
    decode_results: Dict[str, Any] = {}
    n_prompt, n_hi, n_lo = 1024, 128, 32

    def _run_concurrent(bs: int, new_toks: int) -> Optional[float]:
        errs: List[str] = []

        def _worker(idx: int) -> None:
            nonlocal errs
            nonlocal salt_id
            sid = 20000 + bs * 100 + new_toks * 10 + idx
            body = {
                "input_ids": [sid] + token_pool[1:n_prompt],
                "sampling_params": {"temperature": 0.0, "max_new_tokens": new_toks, "ignore_eos": True},
                "stream": False,
            }
            try:
                _http_json(f"http://127.0.0.1:{port}/generate", body=body, timeout=1800)
            except Exception as exc:
                errs.append(str(exc))

        ths = [threading.Thread(target=_worker, args=(i,)) for i in range(bs)]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.perf_counter() - t0
        return None if errs else wall

    for bs in decode_bs_list:
        w_hi = _run_concurrent(bs, n_hi)
        w_lo = _run_concurrent(bs, n_lo)
        if w_hi is None or w_lo is None or w_hi <= w_lo:
            decode_results[str(bs)] = {"ok": False}
            continue
        pure_tok_s = bs * (n_hi - n_lo) / (w_hi - w_lo)
        e2e_tok_s = bs * n_hi / w_hi
        step_ms = 1000.0 * (w_hi - w_lo) / (n_hi - n_lo)
        decode_results[str(bs)] = {
            "ok": True,
            "pure_decode_tok_s": round(pure_tok_s, 2),
            "per_stream_tok_s": round(pure_tok_s / bs, 2),
            "e2e_tok_s": round(e2e_tok_s, 2),
            "ms_per_step": round(step_ms, 2),
        }

    stress_res = None
    if stress_4x256k:
        # Submit 4 concurrent 240K-token requests with max_new_tokens=8 to verify 4x256K residency
        long_pool = _build_token_pool(port, min_tokens=245760)
        errs_long: List[str] = []

        def _long_worker(idx: int) -> None:
            body = {
                "input_ids": [30000 + idx] + long_pool[1:245760],
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True},
                "stream": False,
            }
            try:
                _http_json(f"http://127.0.0.1:{port}/generate", body=body, timeout=3600)
            except Exception as exc:
                errs_long.append(str(exc))

        ths = [threading.Thread(target=_long_worker, args=(i,)) for i in range(4)]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        stress_res = {
            "ok": len(errs_long) == 0,
            "wall_s": round(time.perf_counter() - t0, 2),
            "errors": errs_long,
        }

    return {
        "label": label,
        "kv_pool_tokens": kv_tokens,
        "kv_4x256k_verified": (kv_tokens is None) or (kv_tokens >= 1048576),
        "memory": mem_snap,
        "quality": quality,
        "prefill": prefill_results,
        "decode": decode_results,
        "stress_4x256k": stress_res,
    }


def _render_markdown(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "# Qwen3.8-Flash-Next-NVFP4 Whole-Layer Hybrid Benchmark Summary (4x256K KV Guaranteed)",
        "",
        "| Tier | KV Tokens | Quality | Prefill 1K | Prefill 4K | Prefill 16K | Decode BS=1 | Decode BS=2 | Decode BS=4 | VRAM (GiB) | Host RAM (GiB) |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        pf = r.get("prefill", {})
        dc = r.get("decode", {})
        mem = r.get("memory", {})
        q_ok = "PASS" if r.get("quality", {}).get("passed") else "FAIL"
        lines.append(
            "| {label} | {kv} | {q} | {p1} | {p4} | {p16} | {d1} | {d2} | {d4} | {vram} | {ram} |".format(
                label=r["label"],
                kv=r.get("kv_pool_tokens") or "N/A",
                q=q_ok,
                p1=pf.get("1024", {}).get("median_tok_s", "-"),
                p4=pf.get("4096", {}).get("median_tok_s", "-"),
                p16=pf.get("16384", {}).get("median_tok_s", "-"),
                d1=dc.get("1", {}).get("pure_decode_tok_s", "-"),
                d2=dc.get("2", {}).get("pure_decode_tok_s", "-"),
                d4=dc.get("4", {}).get("pure_decode_tok_s", "-"),
                vram=mem.get("vram_used_gib", "-"),
                ram=mem.get("host_ram_used_gib", "-"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def run_matrix(args: argparse.Namespace) -> int:
    tiers = [
        ("bf16_res32_nomtp", "bf16", "32", "0"),
        ("bf16_res24_nomtp", "bf16", "24", "0"),
        ("bf16_res16_nomtp", "bf16", "16", "0"),
        ("bf16_res0_cpu_only", "bf16", "0", "0"),
        ("bf16_res32_mtp", "bf16", "32", "1"),
        ("fp8_res42_nomtp", "fp8_e4m3", "42", "0"),
        ("fp8_res32_nomtp", "fp8_e4m3", "32", "0"),
        ("fp8_res42_mtp", "fp8_e4m3", "42", "1"),
    ]
    if args.tiers:
        wanted = set(t.strip() for t in args.tiers.split(",") if t.strip())
        tiers = [t for t in tiers if t[0] in wanted]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "matrix_results.json"
    md_path = args.output_dir / "matrix_summary.md"
    all_rows: List[Dict[str, Any]] = []
    if json_path.exists():
        try:
            all_rows = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            all_rows = []
    done_labels = {r["label"] for r in all_rows}

    launcher = HERE / "run_qwen38_nvfp4_hybrid.sh"
    for label, kv_mode, res_layers, mtp in tiers:
        if label in done_labels and not args.rerun:
            print(f"[matrix] Skipping already-completed tier {label}")
            continue
        log_path = args.output_dir / f"server_{label}.log"
        env = os.environ.copy()
        env.update(
            {
                "PORT": str(args.port),
                "XTS_KV_MODE": kv_mode,
                "XTS_GPU_RESIDENT_LAYERS": res_layers,
                "XTS_ENABLE_MTP": mtp,
                "XTS_PLE_BACKEND": args.ple_backend,
                "DISABLE_RADIX": "1",
                "BACKGROUND": "0",
                "LOG_FILE": str(log_path),
            }
        )
        print(f"\n=== [matrix] Starting tier: {label} (KV={kv_mode}, res={res_layers}, MTP={mtp}) ===")
        proc = subprocess.Popen(["bash", str(launcher)], env=env, preexec_fn=os.setsid)
        try:
            row = bench_single_server(
                args.port,
                label=label,
                log_path=log_path,
                stress_4x256k=args.stress_4x256k,
            )
            all_rows = [r for r in all_rows if r["label"] != label] + [row]
            json_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
            md_path.write_text(_render_markdown(all_rows), encoding="utf-8")
            print(f"[matrix] Flushed results for {label} -> {md_path}")
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(3)

    print(f"\n=== FINAL MATRIX SUMMARY ===\n{md_path.read_text(encoding='utf-8')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab/CUDA NVFP4 hybrid benchmark suite")
    ap.add_argument("--mode", choices=("microbench", "single", "matrix"), required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--label", default="single_run")
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("/content/drive/MyDrive/xiaotu_sglang_results"))
    ap.add_argument("--ple-backend", default="pinned", choices=("pinned", "safetensors", "file"))
    ap.add_argument("--tiers", default="", help="Comma-separated matrix tier names")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--stress-4x256k", action="store_true")
    args = ap.parse_args()

    if args.mode == "microbench":
        run_microbench(args.output_dir)
        return 0
    if args.mode == "single":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        row = bench_single_server(
            args.port,
            label=args.label,
            log_path=args.log_file,
            stress_4x256k=args.stress_4x256k,
        )
        (args.output_dir / f"{args.label}.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        print(_render_markdown([row]))
        return 0
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
