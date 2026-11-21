"""QFNMX 调试用：当前正在执行的 decoder 层号（供跨模块探针配对使用）。

为什么需要它：fused_experts 里拿不到 layer_id，但因果性判据必须**同层配对**
（否则会把 layer0 的路由和 layer47 的路由拿来比，得到假结论）。
成本：一次全局 dict 写，仅在层循环里更新，无 GPU 同步。
"""

CUR = {"layer": -1}


def set_layer(i: int) -> None:
    CUR["layer"] = int(i)


def get_layer() -> int:
    return CUR["layer"]
