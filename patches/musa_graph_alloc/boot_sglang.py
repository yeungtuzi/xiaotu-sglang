"""启动引导：先装 arena allocator，再跑 sglang.launch_server（保持 argv 不变）。"""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import install_arena_alloc as iaa
iaa.install(arena_mb=int(os.environ.get("MUSA_GRAPH_ARENA_MB", "6144")))
# 让图捕获进入捕获模式（由 arena 垫片钩子调用）
runpy.run_module("sglang.launch_server", run_name="__main__")
