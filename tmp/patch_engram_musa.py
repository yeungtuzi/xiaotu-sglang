import ast, os, shutil
p = "/h/sglang-qsa/python/sglang/srt/layers/engram.py"
src = open(p).read()
if "QFNMX_ENGRAM_MUSA" in src:
    print("already"); raise SystemExit

old1 = """    if _is_hip:
        return False
    from cuda.bindings import driver

    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    err, uses_host_page_tables = driver.cuDeviceGetAttribute(attr, device)
    return err == driver.CUresult.CUDA_SUCCESS and uses_host_page_tables == 0"""
new1 = """    if _is_hip:
        return False
    try:  # QFNMX_ENGRAM_MUSA: MUSA 没有 cuda-python，按"无 ATS"处理
        from cuda.bindings import driver
    except Exception:
        return False

    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    err, uses_host_page_tables = driver.cuDeviceGetAttribute(attr, device)
    return err == driver.CUresult.CUDA_SUCCESS and uses_host_page_tables == 0"""

old2 = """    if not _is_hip:
        return host_ptr
    device_ptr = ctypes.c_void_p()
    err = _hip_runtime().hipHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)"""
new2 = """    # QFNMX_ENGRAM_MUSA: MUSA 用 musaHostGetDevicePointer，语义与 HIP 相同
    import torch as _torch
    if getattr(_torch.version, "musa", None):
        lib = ctypes.CDLL("libmusart.so", mode=ctypes.RTLD_GLOBAL)
        dev = ctypes.c_void_p()
        rc = lib.musaHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(host_ptr), 0)
        if rc != 0 or not dev.value:
            raise RuntimeError(f"musaHostGetDevicePointer failed: {rc}")
        return dev.value
    if not _is_hip:
        return host_ptr
    device_ptr = ctypes.c_void_p()
    err = _hip_runtime().hipHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)"""

for old, new, tag in ((old1, new1, "sorted_host_reads"), (old2, new2, "registered_device_ptr")):
    if old not in src:
        print("anchor missing:", tag); raise SystemExit(1)
    src = src.replace(old, new, 1)

shutil.copy(p, p + ".bak_qfnmx_engram")
ast.parse(src)
open(p, "w").write(src)
print("patched engram for MUSA")
