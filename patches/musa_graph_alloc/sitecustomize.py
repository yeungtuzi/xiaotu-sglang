"""解释器启动即安装 arena allocator（子进程同样生效）。

只在 MUSA_GRAPH_ALLOC=1 时动作；只装分配器，不分配竞技场
（竞技场在首次进入捕获模式时按需创建，避免每个进程白占显存）。
"""
import os

if os.environ.get("MUSA_GRAPH_ALLOC") == "1":
    try:
        import install_arena_alloc as _iaa
        _iaa.install(arena_mb=int(os.environ.get("MUSA_GRAPH_ARENA_MB", "6144")))
    except Exception as _e:  # 安装失败不应阻断启动
        print(f"[ARENA-ALLOC] 安装失败: {_e}", flush=True)
