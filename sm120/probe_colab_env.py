#!/usr/bin/env python3
"""1-minute standalone Colab / cloud GPU probe for Qwen3.8-Flash-Next-NVFP4 hybrid inference.

Runs BEFORE downloading the 123.5 GiB model so you don't waste GPU compute units:
  - GPU model, VRAM (GiB), compute capability (SM120 vs SM80/SM90), PCIe link & H2D bandwidth
  - CPU model, core count, NUMA nodes, ISA flags (avx512bf16 / avx512vbmi / avx512vnni / avx2)
  - System RAM (`MemTotal` / `MemAvailable`), `/dev/shm` size
  - Free disk space on `/` and `/content` (needs >= 145 GiB for 123.5 GiB weights + repos)
  - Python / torch / CUDA / nvcc / g++ / flashinfer / triton / hf_transfer availability
  - HuggingFace download speed test (20 MB probe)
  - Automatic 4x256K (`1,048,576` tokens) KV Cache whole-layer residency recommendation
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cuda_hybrid_nvfp4_moe import plan_vram_budget  # noqa: E402


def _run(cmd: list[str], timeout: int = 10) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, text=True)
        return out.strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def _read_meminfo() -> dict[str, float]:
    info: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) != 2:
                continue
            k = parts[0].strip()
            vals = parts[1].strip().split()
            if vals and vals[0].isdigit():
                info[k] = int(vals[0]) / float(1024 * 1024)  # GiB
    except Exception:
        pass
    return info


def _read_cpuinfo() -> dict[str, object]:
    model = "unknown"
    flags: set[str] = set()
    cores = os.cpu_count() or 1
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        for line in txt.splitlines():
            if line.startswith("model name") and model == "unknown":
                model = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].strip().split())
    except Exception:
        pass
    want_flags = [
        "avx2",
        "fma",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512vnni",
        "avx512_vbmi",
        "avx512vbmi",
        "avx512_bf16",
        "avx512bf16",
    ]
    has = {
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
        "avx512_vnni": ("avx512_vnni" in flags or "avx512vnni" in flags),
        "avx512_vbmi": ("avx512_vbmi" in flags or "avx512vbmi" in flags),
        "avx512_bf16": ("avx512_bf16" in flags or "avx512bf16" in flags),
    }
    if has["avx512f"] and has["avx512_bf16"] and has["avx512_vbmi"]:
        rec_variant = "avx512_bf16_vbmi"
    elif has["avx512f"] and has["avx512_vnni"]:
        rec_variant = "avx512_vnni"
    elif has["avx512f"]:
        rec_variant = "avx512_base"
    elif has["avx2"]:
        rec_variant = "avx2"
    else:
        rec_variant = "scalar"
    return {
        "model": model,
        "logical_cpus": cores,
        "isa": {k: v for k, v in has.items()},
        "recommended_xiaotu_moe_variant": rec_variant,
        "raw_flags_sample": sorted(f for f in want_flags if f in flags),
    }


def _probe_disk() -> dict[str, dict[str, float]]:
    disks: dict[str, dict[str, float]] = {}
    for p in ["/", "/content", "/tmp", "/dev/shm"]:
        if os.path.exists(p):
            u = shutil.disk_usage(p)
            disks[p] = {
                "total_gib": round(u.total / float(1024**3), 2),
                "free_gib": round(u.free / float(1024**3), 2),
            }
    return disks


def _probe_gpu_and_bw() -> dict[str, object]:
    res: dict[str, object] = {
        "nvidia_smi": _run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader",
            ]
        )
    }
    try:
        import torch

        res["torch_version"] = torch.__version__
        res["torch_cuda"] = torch.version.cuda
        res["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gib = props.total_memory / float(1024**3)
            res["gpu_name"] = props.name
            res["sm"] = f"sm_{props.major}{props.minor}"
            res["vram_gib"] = round(vram_gib, 2)
            res["sm_count"] = props.multi_processor_count
            # Quick pinned H2D + device copy bandwidth microbench (256 MiB)
            nbytes = 256 * 1024 * 1024
            try:
                h = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                d = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
                d2 = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
                d.copy_(h, non_blocking=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(4):
                    d.copy_(h, non_blocking=False)
                torch.cuda.synchronize()
                dt_h2d = (time.perf_counter() - t0) / 4.0
                res["h2d_pinned_gbps"] = round((nbytes / dt_h2d) / 1e9, 2)

                d2.copy_(d)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    d2.copy_(d)
                torch.cuda.synchronize()
                dt_d2d = (time.perf_counter() - t0) / 10.0
                res["d2d_gbps"] = round((2.0 * nbytes / dt_d2d) / 1e9, 1)
                del h, d, d2
                torch.cuda.empty_cache()
            except Exception as exc:
                res["bw_probe_err"] = str(exc)
    except Exception as exc:
        res["torch_err"] = str(exc)

    for pkg in ("triton", "flashinfer", "sglang", "transformers", "hf_transfer", "pybind11"):
        try:
            mod = __import__(pkg)
            res[f"pkg_{pkg}"] = getattr(mod, "__version__", "installed")
        except Exception:
            res[f"pkg_{pkg}"] = "MISSING"
    return res


def _probe_hf_speed() -> dict[str, object]:
    url = "https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/resolve/main/model.safetensors.index.json"
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        total = 0
        with urllib.request.urlopen(req, timeout=20) as r:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
        dt = max(1e-6, time.perf_counter() - t0)
        mbps = (total / (1024 * 1024)) / dt
        return {
            "ok": True,
            "bytes": total,
            "seconds": round(dt, 2),
            "single_stream_MBps": round(mbps, 1),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main() -> int:
    mem = _read_meminfo()
    cpu = _read_cpuinfo()
    disks = _probe_disk()
    gpu = _probe_gpu_and_bw()
    hf = _probe_hf_speed()

    vram_gib = float(gpu.get("vram_gib") or 95.5)
    avail_ram_gib = float(mem.get("MemAvailable") or mem.get("MemTotal") or 0.0)
    plan_bf16 = plan_vram_budget(vram_gib=vram_gib, kv_mode="bf16", enable_mtp=True)
    plan_fp8 = plan_vram_budget(vram_gib=vram_gib, kv_mode="fp8_e4m3", enable_mtp=True)

    ple_backend = (
        "pinned"
        if avail_ram_gib >= plan_bf16["total_host_ram_pinned_gib"]
        else "safetensors"
    )
    max_disk = max((v["free_gib"] for k, v in disks.items() if k != "/dev/shm"), default=0.0)

    report = {
        "gpu": gpu,
        "cpu": cpu,
        "memory_gib": {k: round(v, 2) for k, v in mem.items() if k in ("MemTotal", "MemAvailable", "SwapTotal")},
        "disks_gib": disks,
        "tools": {
            "g++": _run(["g++", "--version"]).splitlines()[0],
            "nvcc": _run(["nvcc", "--version"]).splitlines()[-1],
            "git": _run(["git", "--version"]),
        },
        "huggingface_probe": hf,
        "plans_4x256k": {
            "bf16_kv": plan_bf16,
            "fp8_kv": plan_fp8,
        },
        "recommendation": {
            "has_rtx_pro_6000_sm120": gpu.get("sm") == "sm_120",
            "disk_sufficient_for_124gib_model": max_disk >= 145.0,
            "XTS_PLE_BACKEND": ple_backend,
            "bf16_kv_resident_layers": plan_bf16["recommended_resident_layers"],
            "fp8_kv_resident_layers": plan_fp8["recommended_resident_layers"],
            "xiaotu_moe_variant": cpu["recommended_xiaotu_moe_variant"],
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== COPY-PASTE SUMMARY ===")
    print(f"GPU: {gpu.get('gpu_name', gpu.get('nvidia_smi'))} | SM={gpu.get('sm')} | VRAM={vram_gib:.1f} GiB")
    print(f"CPU: {cpu['model']} ({cpu['logical_cpus']} vCPU) -> xiaotu_moe ONLY={cpu['recommended_xiaotu_moe_variant']}")
    print(f"RAM: total={mem.get('MemTotal', 0):.1f} GiB, avail={avail_ram_gib:.1f} GiB -> PLE_BACKEND={ple_backend}")
    print(f"Disk max free: {max_disk:.1f} GiB (need >= 145 GiB for 123.5 GiB model)")
    print(
        f"4x256K BF16 KV plan -> resident={plan_bf16['recommended_resident_layers']}/48 layers "
        f"(max={plan_bf16['max_resident_layers']}), KV={plan_bf16['kv_total_gib']} GiB"
    )
    print(
        f"4x256K FP8  KV plan -> resident={plan_fp8['recommended_resident_layers']}/48 layers "
        f"(max={plan_fp8['max_resident_layers']}), KV={plan_fp8['kv_total_gib']} GiB"
    )
    if gpu.get("sm") != "sm_120":
        print("WARN: Current GPU is NOT SM120 (RTX PRO 6000). Check Colab Runtime -> Change runtime type!")
    if max_disk < 145.0:
        print("WARN: Free disk < 145 GiB! Clear cache or mount extra storage before downloading model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
