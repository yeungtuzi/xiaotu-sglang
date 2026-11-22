#!/usr/bin/env python3
"""查询 MUSA 的 P2P 链路属性（含 MTLink），判断 MTLink 是否真的在用。

`MU_DEVICE_P2P_ATTRIBUTE_MTLINK_PORT_COUNT`(=5) 只有"走 MTLink 传输"时才非零。
另把 0..6 全部属性打出来，方便对照头文件里的枚举。

用法：python musa_p2p_attrs.py [src] [dst]
"""
import ctypes
import sys

LIB = "/usr/local/musa-4.3.5/lib/libmusart.so"
rt = ctypes.CDLL(LIB)
rt.musaDeviceGetP2PAttribute.restype = ctypes.c_int
rt.musaDeviceGetP2PAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int]
rt.musaGetDeviceCount.restype = ctypes.c_int
rt.musaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]

NAMES = {
    0: "PERFORMANCE_RANK",
    1: "ACCESS_SUPPORTED",
    2: "NATIVE_ATOMIC_SUPPORTED",
    3: "ATOMIC_SUPPORTED",
    4: "P2P_ATTR_MAX",
    5: "MTLINK_PORT_COUNT",
}
# 头文件里 MTLINK_PORT_COUNT = 5；把 0..8 全扫一遍更保险

def main():
    n = ctypes.c_int()
    rt.musaGetDeviceCount(ctypes.byref(n))
    print(f"device_count = {n.value}")
    pairs = [(1, 2), (0, 1), (2, 3), (0, 3)]
    if len(sys.argv) == 3:
        pairs = [(int(sys.argv[1]), int(sys.argv[2]))]
    for src, dst in pairs:
        print(f"--- {src} -> {dst} ---")
        for attr in range(0, 9):
            v = ctypes.c_int(-12345)
            rc = rt.musaDeviceGetP2PAttribute(ctypes.byref(v), attr, src, dst)
            tag = NAMES.get(attr, f"attr{attr}")
            print(f"  {tag:26s} rc={rc:<3d} value={v.value}")


if __name__ == "__main__":
    main()
