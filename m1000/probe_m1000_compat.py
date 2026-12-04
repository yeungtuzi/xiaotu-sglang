#!/usr/bin/env python3
"""Empirical compatibility probe for xiaotu-sglang on Moore Threads M1000 (mp_22, unified memory)."""

import ctypes
import ctypes.util
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
import triton
import triton.language as tl


RESULTS = {}


def section(name):
    print(f"\n==================== {name} ====================", flush=True)


def read_meminfo_kb():
    out = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                k = parts[0][:-1]
                if k in ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached"):
                    out[k] = int(parts[1])
    return out


def probe_device_and_stack():
    section("1. DEVICE & SOFTWARE STACK")
    import importlib.metadata as ilm
    import mate
    import sglang
    import transformers

    def pkg_ver(name, mod=None):
        try:
            return ilm.version(name)
        except Exception:
            return getattr(mod, "__version__", "installed") if mod is not None else "not-found"

    props = torch.musa.get_device_properties(0)
    free_b, total_b = torch.musa.mem_get_info(0)
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_musa": torch_musa.__version__,
        "triton_musa": pkg_ver("triton_musa", triton),
        "tilelang_musa": pkg_ver("tilelang_musa"),
        "mate": pkg_ver("mate", mate),
        "sglang": pkg_ver("sglang", sglang),
        "sglang_kernel": pkg_ver("sglang_kernel"),
        "transformers": transformers.__version__,
        "device_name": torch.musa.get_device_name(0),
        "capability": list(torch.musa.get_device_capability(0)),
        "multi_processor_count": int(props.multi_processor_count),
        "total_memory_mib": round(total_b / (1024**2), 2),
        "free_memory_mib": round(free_b / (1024**2), 2),
        "sglang_path": sglang.__file__,
    }
    for k, v in info.items():
        print(f"  {k}: {v}", flush=True)
    RESULTS["device_and_stack"] = info


def probe_dtypes_and_gemm():
    section("2. DTYPE & GEMM CAPABILITIES")
    dev = torch.device("musa:0")
    dtype_res = {}
    torch.manual_seed(42)
    for dt_name, dt, tol in [
        ("float16", torch.float16, 5e-2),
        ("bfloat16", torch.bfloat16, 2e-1),
        ("float32", torch.float32, 1e-3),
    ]:
        try:
            a1 = torch.randn(64, 128, device=dev, dtype=dt)
            b1 = torch.randn(128, 64, device=dev, dtype=dt)
            a2 = torch.randn(64, 128, device=dev, dtype=dt) * 1.3 + 0.2
            b2 = torch.randn(128, 64, device=dev, dtype=dt) * 0.9 - 0.1
            c1 = a1 @ b1
            c2 = a2 @ b2
            torch.musa.synchronize()
            ref1 = a1.cpu().float() @ b1.cpu().float()
            ref2 = a2.cpu().float() @ b2.cpu().float()
            err1 = float((c1.cpu().float() - ref1).abs().max().item())
            err2 = float((c2.cpu().float() - ref2).abs().max().item())
            diff_inputs = not torch.allclose(c1.cpu().float(), c2.cpu().float())
            ok = diff_inputs and err1 < tol and err2 < tol
            dtype_res[dt_name] = {
                "ok": ok,
                "err1": round(err1, 6),
                "err2": round(err2, 6),
                "outputs_differ": diff_inputs,
            }
            print(f"  matmul {dt_name}: ok={ok} err1={err1:.6f} err2={err2:.6f} differ={diff_inputs}", flush=True)
        except Exception as e:
            dtype_res[dt_name] = {"ok": False, "error": str(e)}
            print(f"  matmul {dt_name}: FAIL {e}", flush=True)

    # FP8 cast/dequant check (needed for FP8 PLE table) + _scaled_mm expected unsupported check
    try:
        x1 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 0.5
        x2 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16) * 1.1 + 0.3
        f1 = x1.to(torch.float8_e4m3fn)
        f2 = x2.to(torch.float8_e4m3fn)
        d1 = f1.to(torch.bfloat16)
        d2 = f2.to(torch.bfloat16)
        torch.musa.synchronize()
        differ = not torch.allclose(d1.cpu().float(), d2.cpu().float())
        err1 = float((d1.cpu().float() - x1.cpu().float()).abs().max().item())
        dtype_res["fp8_cast_dequant"] = {"ok": differ and err1 < 0.5, "max_err": round(err1, 4), "outputs_differ": differ}
        print(f"  fp8 cast+dequant: ok={dtype_res['fp8_cast_dequant']['ok']} max_err={err1:.4f} differ={differ}", flush=True)
    except Exception as e:
        dtype_res["fp8_cast_dequant"] = {"ok": False, "error": str(e)}
        print(f"  fp8 cast+dequant: FAIL {e}", flush=True)

    try:
        xf = torch.randn(64, 64, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        sc = torch.ones(1, device=dev, dtype=torch.float32)
        _ = torch._scaled_mm(xf, xf.T, scale_a=sc, scale_b=sc, out_dtype=torch.bfloat16)
        torch.musa.synchronize()
        dtype_res["fp8_scaled_mm"] = {"ok": True}
        print("  fp8 _scaled_mm: OK", flush=True)
    except Exception as e:
        dtype_res["fp8_scaled_mm"] = {"ok": False, "error": str(e).splitlines()[0]}
        print(f"  fp8 _scaled_mm: UNSUPPORTED ({dtype_res['fp8_scaled_mm']['error']})", flush=True)

    RESULTS["dtypes_and_gemm"] = dtype_res


@triton.jit
def _vadd_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(o_ptr + offs, x + y, mask=mask)


@triton.jit
def _dot64_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
):
    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 64)
    offs_k = tl.arange(0, 64)
    a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    acc = tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)


def probe_triton_musa():
    section("3. TRITON-MUSA ON mp_22")
    dev = torch.device("musa:0")
    res = {}
    try:
        n = 4096
        x1 = torch.randn(n, device=dev, dtype=torch.float32)
        y1 = torch.randn(n, device=dev, dtype=torch.float32)
        x2 = torch.randn(n, device=dev, dtype=torch.float32) * 2.0 + 1.0
        y2 = torch.randn(n, device=dev, dtype=torch.float32) * 0.5 - 0.5
        o1 = torch.empty_like(x1)
        o2 = torch.empty_like(x2)
        _vadd_kernel[(triton.cdiv(n, 256),)](x1, y1, o1, n, BLOCK=256)
        _vadd_kernel[(triton.cdiv(n, 256),)](x2, y2, o2, n, BLOCK=256)
        torch.musa.synchronize()
        e1 = float((o1 - (x1 + y1)).abs().max().item())
        e2 = float((o2 - (x2 + y2)).abs().max().item())
        differ = not torch.allclose(o1.cpu(), o2.cpu())
        res["vadd"] = {"ok": differ and e1 < 1e-5 and e2 < 1e-5, "err1": e1, "err2": e2, "differ": differ}
        print(f"  triton vadd: ok={res['vadd']['ok']} err1={e1:.2e} err2={e2:.2e} differ={differ}", flush=True)
    except Exception as e:
        res["vadd"] = {"ok": False, "error": str(e)}
        print(f"  triton vadd: FAIL {e}", flush=True)

    for dt_name, dt, tol in [("bfloat16", torch.bfloat16, 3e-1), ("float16", torch.float16, 1e-1)]:
        try:
            a1 = torch.randn(64, 64, device=dev, dtype=dt)
            b1 = torch.randn(64, 64, device=dev, dtype=dt)
            a2 = torch.randn(64, 64, device=dev, dtype=dt) * 1.4 - 0.3
            b2 = torch.randn(64, 64, device=dev, dtype=dt) * 0.8 + 0.2
            c1 = torch.empty((64, 64), device=dev, dtype=torch.float32)
            c2 = torch.empty((64, 64), device=dev, dtype=torch.float32)
            _dot64_kernel[(1,)](a1, b1, c1, 64, 1, 64, 1, 64, 1)
            _dot64_kernel[(1,)](a2, b2, c2, 64, 1, 64, 1, 64, 1)
            torch.musa.synchronize()
            ref1 = a1.cpu().float() @ b1.cpu().float()
            ref2 = a2.cpu().float() @ b2.cpu().float()
            e1 = float((c1.cpu() - ref1).abs().max().item())
            e2 = float((c2.cpu() - ref2).abs().max().item())
            differ = not torch.allclose(c1.cpu(), c2.cpu())
            ok = differ and e1 < tol and e2 < tol
            res[f"tl_dot_{dt_name}"] = {"ok": ok, "err1": round(e1, 5), "err2": round(e2, 5), "differ": differ}
            print(f"  triton tl.dot {dt_name}: ok={ok} err1={e1:.5f} err2={e2:.5f} differ={differ}", flush=True)
        except Exception as e:
            res[f"tl_dot_{dt_name}"] = {"ok": False, "error": str(e).splitlines()[0]}
            print(f"  triton tl.dot {dt_name}: FAIL {e}", flush=True)

    RESULTS["triton_musa"] = res


def _load_musart():
    path = ctypes.util.find_library("musart") or "libmusart.so"
    lib = ctypes.CDLL(path)
    P = ctypes.c_void_p
    lib.musaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.musaDeviceGetAttribute.restype = ctypes.c_int
    lib.musaHostAlloc.argtypes = [ctypes.POINTER(P), ctypes.c_size_t, ctypes.c_uint]
    lib.musaHostAlloc.restype = ctypes.c_int
    lib.musaHostGetDevicePointer.argtypes = [ctypes.POINTER(P), P, ctypes.c_uint]
    lib.musaHostGetDevicePointer.restype = ctypes.c_int
    lib.musaFreeHost.argtypes = [P]
    lib.musaFreeHost.restype = ctypes.c_int
    return lib


def probe_unified_memory():
    section("4. UNIFIED MEMORY ARCHITECTURE VERIFICATION")
    lib = _load_musart()
    attrs = {}
    for name, attr in [
        ("integrated", 18),
        ("canMapHostMemory", 19),
        ("unifiedAddressing", 41),
        ("managedMemory", 83),
        ("concurrentManagedAccess", 89),
        ("pageableMemoryAccess", 88),
    ]:
        val = ctypes.c_int(-999)
        rc = lib.musaDeviceGetAttribute(ctypes.byref(val), attr, 0)
        attrs[name] = {"rc": rc, "val": val.value}
        print(f"  attr {name}({attr}): rc={rc} val={val.value}", flush=True)

    # Physical pool sharing test: 256 MiB device tensor vs 256 MiB mapped host alloc
    gc.collect()
    torch.musa.empty_cache()
    torch.musa.synchronize()
    m0 = read_meminfo_kb()
    g0_free, _ = torch.musa.mem_get_info(0)

    n_floats = 64 * 1024 * 1024  # 256 MiB
    t_dev = torch.ones(n_floats, dtype=torch.float32, device="musa:0")
    t_dev.add_(1.0)
    torch.musa.synchronize()
    m1 = read_meminfo_kb()
    g1_free, _ = torch.musa.mem_get_info(0)
    dev_host_avail_delta_mib = round((m0["MemAvailable"] - m1["MemAvailable"]) / 1024.0, 2)
    dev_musa_free_delta_mib = round((g0_free - g1_free) / (1024**2), 2)
    print(
        f"  [256 MiB musa tensor] host MemAvailable delta={dev_host_avail_delta_mib} MiB, "
        f"musa mem_get_info free delta={dev_musa_free_delta_mib} MiB",
        flush=True,
    )

    del t_dev
    gc.collect()
    torch.musa.empty_cache()
    torch.musa.synchronize()

    m2 = read_meminfo_kb()
    g2_free, _ = torch.musa.mem_get_info(0)
    host_ptr = ctypes.c_void_p()
    nbytes = 256 * 1024 * 1024
    rc_alloc = lib.musaHostAlloc(ctypes.byref(host_ptr), nbytes, 2)  # musaHostAllocMapped
    assert rc_alloc == 0, f"musaHostAlloc failed rc={rc_alloc}"
    # Touch every 4KB page from CPU
    mv = memoryview((ctypes.c_uint8 * nbytes).from_address(host_ptr.value)).cast("B")
    mv[0::4096] = b"\x01" * (nbytes // 4096)
    del mv
    m3 = read_meminfo_kb()
    g3_free, _ = torch.musa.mem_get_info(0)
    mapped_host_avail_delta_mib = round((m2["MemAvailable"] - m3["MemAvailable"]) / 1024.0, 2)
    mapped_musa_free_delta_mib = round((g2_free - g3_free) / (1024**2), 2)
    rc_free = lib.musaFreeHost(host_ptr)
    assert rc_free == 0, f"musaFreeHost failed rc={rc_free}"
    print(
        f"  [256 MiB mapped host alloc] host MemAvailable delta={mapped_host_avail_delta_mib} MiB, "
        f"musa mem_get_info free delta={mapped_musa_free_delta_mib} MiB",
        flush=True,
    )

    # Zero-copy coherence test (Pattern A and Pattern B)
    n_elem = 4096
    zc_bytes = n_elem * 4
    zc_host = ctypes.c_void_p()
    zc_dev = ctypes.c_void_p()
    assert lib.musaHostAlloc(ctypes.byref(zc_host), zc_bytes, 2) == 0
    assert lib.musaHostGetDevicePointer(ctypes.byref(zc_dev), zc_host, 0) == 0

    storage = torch._C._construct_storage_from_data_pointer(zc_dev.value, torch.device("musa:0"), zc_bytes)
    t_zc = torch.empty(0, dtype=torch.float32, device="musa:0").set_(storage, 0, (n_elem,))
    assert t_zc.data_ptr() == zc_dev.value
    cpu_arr = (ctypes.c_float * n_elem).from_address(zc_host.value)

    # Pattern A
    pat_a = [1.0 + i * 0.5 for i in range(n_elem)]
    for i, v in enumerate(pat_a):
        cpu_arr[i] = v
    t_zc.mul_(2.0)
    torch.musa.synchronize()
    out_a = [cpu_arr[i] for i in range(n_elem)]
    max_err_a = max(abs(out_a[i] - 2.0 * pat_a[i]) for i in range(n_elem))

    # Pattern B
    pat_b = [-3.0 + i * 0.25 for i in range(n_elem)]
    for i, v in enumerate(pat_b):
        cpu_arr[i] = v
    t_zc.mul_(2.0)
    torch.musa.synchronize()
    out_b = [cpu_arr[i] for i in range(n_elem)]
    max_err_b = max(abs(out_b[i] - 2.0 * pat_b[i]) for i in range(n_elem))
    differ_ab = out_a[:16] != out_b[:16]

    del cpu_arr, t_zc, storage
    gc.collect()
    assert lib.musaFreeHost(zc_host) == 0

    zc_ok = differ_ab and max_err_a < 1e-5 and max_err_b < 1e-5
    print(
        f"  [zero-copy coherence] ok={zc_ok} host_ptr==dev_ptr={zc_host.value == zc_dev.value} "
        f"err_A={max_err_a:.2e} err_B={max_err_b:.2e} differ={differ_ab}",
        flush=True,
    )

    RESULTS["unified_memory"] = {
        "attributes": attrs,
        "pool_sharing": {
            "musa_256mib_host_avail_delta_mib": dev_host_avail_delta_mib,
            "musa_256mib_musa_free_delta_mib": dev_musa_free_delta_mib,
            "mapped_256mib_host_avail_delta_mib": mapped_host_avail_delta_mib,
            "mapped_256mib_musa_free_delta_mib": mapped_musa_free_delta_mib,
        },
        "zero_copy": {
            "ok": zc_ok,
            "host_ptr_eq_dev_ptr": zc_host.value == zc_dev.value,
            "max_err_a": max_err_a,
            "max_err_b": max_err_b,
            "differ": differ_ab,
        },
    }


def probe_musa_graph():
    section("5. MUSA GRAPH CAPTURE ON mp_22")
    dev = torch.device("musa:0")
    res = {}

    # Zero-alloc capture + replay with two distinct inputs
    try:
        x = torch.empty(1, 512, device=dev, dtype=torch.bfloat16)
        w = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
        y = torch.empty(1, 512, device=dev, dtype=torch.bfloat16)

        # Warmup outside capture
        torch.mm(x, w, out=y)
        torch.musa.synchronize()

        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            torch.mm(x, w, out=y)
            y.add_(1.0)
        torch.musa.synchronize()

        in1 = torch.randn(1, 512, device=dev, dtype=torch.bfloat16)
        in2 = torch.randn(1, 512, device=dev, dtype=torch.bfloat16) * 2.0 - 0.5

        x.copy_(in1)
        g.replay()
        torch.musa.synchronize()
        out1 = y.clone()

        x.copy_(in2)
        g.replay()
        torch.musa.synchronize()
        out2 = y.clone()

        ref1 = torch.mm(in1, w) + 1.0
        ref2 = torch.mm(in2, w) + 1.0
        e1 = float((out1.cpu().float() - ref1.cpu().float()).abs().max().item())
        e2 = float((out2.cpu().float() - ref2.cpu().float()).abs().max().item())
        differ = not torch.allclose(out1.cpu().float(), out2.cpu().float())
        ok = differ and e1 < 0.5 and e2 < 0.5
        res["zero_alloc_capture"] = {"ok": ok, "err1": round(e1, 5), "err2": round(e2, 5), "differ": differ}
        print(f"  zero-alloc capture+replay: ok={ok} err1={e1:.5f} err2={e2:.5f} differ={differ}", flush=True)
    except Exception as e:
        res["zero_alloc_capture"] = {"ok": False, "error": str(e).splitlines()[0]}
        print(f"  zero-alloc capture+replay: FAIL {e}", flush=True)

    # Alloc inside capture test
    try:
        g2 = torch.musa.MUSAGraph()
        with torch.musa.graph(g2):
            _tmp = torch.empty(1024, device=dev, dtype=torch.float32)
            _tmp.fill_(1.0)
        torch.musa.synchronize()
        res["alloc_during_capture"] = {"allowed": True}
        print("  alloc inside capture: ALLOWED", flush=True)
    except Exception as e:
        res["alloc_during_capture"] = {"allowed": False, "error": str(e).splitlines()[0]}
        print(f"  alloc inside capture: DISALLOWED ({res['alloc_during_capture']['error']})", flush=True)

    RESULTS["musa_graph"] = res


def _fp4_e2m1_val(nib):
    m = nib & 7
    if m == 0:
        mag = 0.0
    elif m == 1:
        mag = 0.5
    else:
        # match mp31_mxfp4_moe_v4.mu: (m + 252) << 22
        import struct
        bits = (m + 252) << 22
        mag = struct.unpack("<f", struct.pack("<I", bits))[0]
    return -mag if (nib & 8) else mag


def probe_compiled_so():
    section("6. COMPILED mp_22 .so FUNCTIONAL & NUMERICAL CHECKS")
    so_dir = Path(os.environ.get("QFNMX_SO_DIR", "/home/lf/xiaotu-sglang/build_m1000_so"))
    dev = torch.device("musa:0")
    cur_s = torch.musa.current_stream()
    stream = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))
    res = {}

    # 1. libqfnmx_empty.so
    p_empty = so_dir / "libqfnmx_empty.so"
    if p_empty.exists():
        try:
            lib = ctypes.CDLL(str(p_empty))
            lib.qfnmx_empty_run.argtypes = [ctypes.c_uint64, ctypes.c_int]
            lib.qfnmx_empty_run.restype = ctypes.c_int
            lib.qfnmx_tiny_run.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
            lib.qfnmx_tiny_run.restype = ctypes.c_int

            rc_e = lib.qfnmx_empty_run(stream, 10)
            t1 = torch.ones(256, device=dev, dtype=torch.float32) * 2.0
            t2 = torch.ones(256, device=dev, dtype=torch.float32) * 5.0
            rc_t1 = lib.qfnmx_tiny_run(stream, t1.data_ptr(), 256, 2)
            rc_t2 = lib.qfnmx_tiny_run(stream, t2.data_ptr(), 256, 2)
            torch.musa.synchronize()
            differ = not torch.allclose(t1.cpu(), t2.cpu())
            ok = rc_e == 0 and rc_t1 == 0 and rc_t2 == 0 and differ
            res["libqfnmx_empty.so"] = {"ok": ok, "rc_empty": rc_e, "rc_tiny": [rc_t1, rc_t2], "differ": differ}
            print(f"  libqfnmx_empty.so: ok={ok} rc=({rc_e},{rc_t1},{rc_t2}) differ={differ}", flush=True)
        except Exception as e:
            res["libqfnmx_empty.so"] = {"ok": False, "error": str(e)}
            print(f"  libqfnmx_empty.so: FAIL {e}", flush=True)
    else:
        res["libqfnmx_empty.so"] = {"ok": False, "error": "not built"}

    # 2. libmp31_bf16_gemv.so
    p_gemv = so_dir / "libmp31_bf16_gemv.so"
    if p_gemv.exists():
        try:
            lib = ctypes.CDLL(str(p_gemv))
            lib.mp31_bf16_gemv_run.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.mp31_bf16_gemv_run.restype = ctypes.c_int

            M, N, K = 2, 256, 512
            torch.manual_seed(7)
            w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.2
            x1 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            x2 = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 1.5 + 0.3
            o1 = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            o2 = torch.empty(M, N, device=dev, dtype=torch.bfloat16)

            rc1 = lib.mp31_bf16_gemv_run(stream, x1.data_ptr(), w.data_ptr(), 0, o1.data_ptr(), M, N, K)
            rc2 = lib.mp31_bf16_gemv_run(stream, x2.data_ptr(), w.data_ptr(), 0, o2.data_ptr(), M, N, K)
            torch.musa.synchronize()
            ref1 = F.linear(x1.cpu().float(), w.cpu().float())
            ref2 = F.linear(x2.cpu().float(), w.cpu().float())
            err1 = float((o1.cpu().float() - ref1).abs().max().item())
            err2 = float((o2.cpu().float() - ref2).abs().max().item())
            differ = not torch.allclose(o1.cpu().float(), o2.cpu().float())
            ok = rc1 == 0 and rc2 == 0 and differ and err1 < 0.25 and err2 < 0.25
            res["libmp31_bf16_gemv.so"] = {
                "ok": ok,
                "rc": [rc1, rc2],
                "max_err1": round(err1, 5),
                "max_err2": round(err2, 5),
                "differ": differ,
            }
            print(
                f"  libmp31_bf16_gemv.so: ok={ok} rc=({rc1},{rc2}) err=({err1:.5f},{err2:.5f}) differ={differ}",
                flush=True,
            )
        except Exception as e:
            res["libmp31_bf16_gemv.so"] = {"ok": False, "error": str(e)}
            print(f"  libmp31_bf16_gemv.so: FAIL {e}", flush=True)
    else:
        res["libmp31_bf16_gemv.so"] = {"ok": False, "error": "not built"}

    # 3. libmp31_mxfp4_moe_v4.so
    p_moe = so_dir / "libmp31_mxfp4_moe_v4.so"
    if p_moe.exists():
        try:
            lib = ctypes.CDLL(str(p_moe))
            lib.mp31_mxfp4_moe_v4_forward.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.mp31_mxfp4_moe_v4_forward.restype = ctypes.c_int

            M, E, H, I, topk = 2, 4, 256, 128, 2
            torch.manual_seed(11)
            w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), device="cpu", dtype=torch.uint8)
            s13_u8 = torch.randint(124, 129, (E, 2 * I, H // 32), device="cpu", dtype=torch.uint8)
            w2_u8 = torch.randint(0, 256, (E, H, I // 2), device="cpu", dtype=torch.uint8)
            s2_u8 = torch.randint(124, 129, (E, H, I // 32), device="cpu", dtype=torch.uint8)
            ids_cpu = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
            wts_cpu = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)

            lut = torch.tensor([_fp4_e2m1_val(i) for i in range(16)], dtype=torch.float32)

            def dequant_mxfp4(wu8, su8):
                # wu8: [E, Rows, K//2], su8: [E, Rows, K//32]
                lo = lut[(wu8 & 0xF).long()]
                hi = lut[((wu8 >> 4) & 0xF).long()]
                w = torch.stack([lo, hi], dim=-1).reshape(wu8.shape[0], wu8.shape[1], -1)
                sc = (2.0 ** (su8.float() - 127.0)).repeat_interleave(32, dim=-1)
                return w * sc

            w13_f = dequant_mxfp4(w13_u8, s13_u8)
            w2_f = dequant_mxfp4(w2_u8, s2_u8)

            def ref_moe(x_bf16_cpu):
                xf = x_bf16_cpu.float()
                out = torch.zeros(M, H, dtype=torch.float32)
                for m in range(M):
                    for k in range(topk):
                        e = int(ids_cpu[m, k])
                        wt = float(wts_cpu[m, k])
                        wg = w13_f[e, :I]
                        wu = w13_f[e, I:]
                        g = xf[m] @ wg.T
                        u = xf[m] @ wu.T
                        act = F.silu(g) * u
                        out[m] += wt * (act @ w2_f[e].T)
                return out

            x1 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.25
            x2 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.4 - 0.1
            w13_d = w13_u8.to(dev)
            s13_d = s13_u8.to(dev)
            w2_d = w2_u8.to(dev)
            s2_d = s2_u8.to(dev)
            ids_d = ids_cpu.to(dev)
            wts_d = wts_cpu.to(dev)
            act_d = torch.empty(M * topk, I, device=dev, dtype=torch.float32)
            out1_d = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
            out2_d = torch.empty(M, H, device=dev, dtype=torch.bfloat16)

            rc1 = lib.mp31_mxfp4_moe_v4_forward(
                stream,
                x1.data_ptr(),
                w13_d.data_ptr(),
                s13_d.data_ptr(),
                w2_d.data_ptr(),
                s2_d.data_ptr(),
                ids_d.data_ptr(),
                wts_d.data_ptr(),
                act_d.data_ptr(),
                out1_d.data_ptr(),
                M,
                H,
                I,
                topk,
                0,
                0,
            )
            rc2 = lib.mp31_mxfp4_moe_v4_forward(
                stream,
                x2.data_ptr(),
                w13_d.data_ptr(),
                s13_d.data_ptr(),
                w2_d.data_ptr(),
                s2_d.data_ptr(),
                ids_d.data_ptr(),
                wts_d.data_ptr(),
                act_d.data_ptr(),
                out2_d.data_ptr(),
                M,
                H,
                I,
                topk,
                0,
                0,
            )
            torch.musa.synchronize()

            ref1 = ref_moe(x1.cpu())
            ref2 = ref_moe(x2.cpu())
            o1c = out1_d.cpu().float()
            o2c = out2_d.cpu().float()
            cos1 = float(F.cosine_similarity(o1c.flatten(), ref1.flatten(), dim=0).item())
            cos2 = float(F.cosine_similarity(o2c.flatten(), ref2.flatten(), dim=0).item())
            err1 = float((o1c - ref1).abs().max().item())
            err2 = float((o2c - ref2).abs().max().item())
            differ = not torch.allclose(o1c, o2c)
            ok = rc1 == 0 and rc2 == 0 and differ and cos1 > 0.999 and cos2 > 0.999
            res["libmp31_mxfp4_moe_v4.so"] = {
                "ok": ok,
                "rc": [rc1, rc2],
                "cos": [round(cos1, 6), round(cos2, 6)],
                "max_err": [round(err1, 4), round(err2, 4)],
                "differ": differ,
            }
            print(
                f"  libmp31_mxfp4_moe_v4.so: ok={ok} rc=({rc1},{rc2}) cos=({cos1:.6f},{cos2:.6f}) "
                f"max_err=({err1:.4f},{err2:.4f}) differ={differ}",
                flush=True,
            )
        except Exception as e:
            traceback.print_exc()
            res["libmp31_mxfp4_moe_v4.so"] = {"ok": False, "error": str(e)}
            print(f"  libmp31_mxfp4_moe_v4.so: FAIL {e}", flush=True)
    else:
        res["libmp31_mxfp4_moe_v4.so"] = {"ok": False, "error": "not built"}

    RESULTS["compiled_so"] = res


def probe_vendor_sglang_gaps():
    section("7. VENDOR sglang-m1000 & Qwen4-NVFP4 GAP CHECK")
    import mate
    import sglang
    from sglang.srt.models.registry import ModelRegistry

    qwen_models = [k for k in ModelRegistry.models.keys() if "qwen" in k.lower()]
    has_qwen4 = "Qwen4MoeForConditionalGeneration" in ModelRegistry.models or "Qwen4ExpForConditionalGeneration" in ModelRegistry.models
    mate_ops = [
        op
        for op in ("gdn_prefill", "gdn_decode", "hyperconnection", "mhc_pre", "mega_moe", "chunk_gated_delta_rule")
        if hasattr(mate, op)
    ]
    res = {
        "sglang_version": sglang.__version__,
        "qwen_models_registered": sorted(qwen_models),
        "has_qwen4_in_vendor_sglang": has_qwen4,
        "mate_available_ops": mate_ops,
    }
    print(f"  sglang version: {sglang.__version__}", flush=True)
    print(f"  has_qwen4_in_vendor_sglang: {has_qwen4}", flush=True)
    print(f"  registered qwen models: {sorted(qwen_models)}", flush=True)
    print(f"  mate ops present: {mate_ops}", flush=True)
    RESULTS["vendor_sglang"] = res


def main():
    probe_device_and_stack()
    probe_dtypes_and_gemm()
    probe_triton_musa()
    probe_unified_memory()
    probe_musa_graph()
    probe_compiled_so()
    probe_vendor_sglang_gaps()

    out_json = Path(__file__).resolve().parent / "probe_m1000_results.json"
    out_json.write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved JSON summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
