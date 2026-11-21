"""对比 MUSA 捕获模式：global/relaxed/thread_local 下能否分配；以及纯 out= 算子。"""
import torchada, torch

x = torch.randn(1024, device="musa")
out = torch.empty_like(x)
pool = torch.musa.graph_pool_handle()


def warm():
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(s):
        for _ in range(3):
            torch.mul(x, 2.0, out=out)
    torch.musa.current_stream().wait_stream(s)
    torch.musa.synchronize()


def run(mode, use_alloc):
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g, pool=pool, capture_error_mode=mode):
            torch.mul(x, 2.0, out=out)          # 纯 out= 算子
            if use_alloc:
                z = torch.empty(64, device="musa")   # 捕获期分配
                torch.add(out, z, out=out)
        g.replay()
        torch.musa.synchronize()
        return "OK"
    except Exception as e:
        return f"FAIL {type(e).__name__}: {str(e)[:70]}"


warm()
for mode in ["global", "relaxed", "thread_local"]:
    print(f"[MODE] {mode} alloc=0 -> {run(mode, False)}")
    torch.musa.synchronize()
for mode in ["global", "relaxed", "thread_local"]:
    print(f"[MODE] {mode} alloc=1 -> {run(mode, True)}")
    torch.musa.synchronize()
