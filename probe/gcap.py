"""逐用例单独进程测试 MUSA graph capture（每个用例独立进程，避免上下文中毒）。"""
import sys, torch
case = sys.argv[1]
d = "musa:0"

def run(name, make, fn):
    try:
        st = make()
        # 预热 + 同步
        for _ in range(3):
            fn(*st)
        torch.musa.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            fn(*st)
        torch.musa.synchronize()
        g.replay()
        torch.musa.synchronize()
        print(f"{name}: OK", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:100]}", flush=True)

if case == "mm_bf16":
    run("mm_bf16_static_out", lambda: (torch.randn(512, 512, device=d, dtype=torch.bfloat16),
                                       torch.randn(512, 512, device=d, dtype=torch.bfloat16),
                                       torch.empty(512, 512, device=d, dtype=torch.bfloat16)),
        lambda a, b, o: torch.mm(a, b, out=o))
elif case == "mm_fp32":
    run("mm_fp32_static_out", lambda: (torch.randn(512, 512, device=d),
                                       torch.randn(512, 512, device=d),
                                       torch.empty(512, 512, device=d)),
        lambda a, b, o: torch.mm(a, b, out=o))
elif case == "bmm":
    run("bmm_bf16", lambda: (torch.randn(4, 128, 256, device=d, dtype=torch.bfloat16),
                             torch.randn(4, 256, 128, device=d, dtype=torch.bfloat16),
                             torch.empty(4, 128, 128, device=d, dtype=torch.bfloat16)),
        lambda a, b, o: torch.bmm(a, b, out=o))
elif case == "linear":
    run("F_linear", lambda: (torch.randn(8, 256, device=d, dtype=torch.bfloat16),
                             torch.randn(512, 256, device=d, dtype=torch.bfloat16)),
        lambda a, w: torch.nn.functional.linear(a, w))
elif case == "addmm":
    run("addmm", lambda: (torch.randn(256, 256, device=d, dtype=torch.bfloat16),
                          torch.randn(256, 256, device=d, dtype=torch.bfloat16),
                          torch.randn(256, 256, device=d, dtype=torch.bfloat16)),
        lambda a, b, c: torch.addmm(c, a, b))
elif case == "stream":
    st = torch.musa.Stream()
    a = torch.randn(256, 256, device=d, dtype=torch.bfloat16); b = torch.randn(256, 256, device=d, dtype=torch.bfloat16)
    try:
        st.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(st):
            for _ in range(3): torch.mm(a, b)
        torch.musa.current_stream().wait_stream(st); torch.musa.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            torch.mm(a, b)
        torch.musa.synchronize(); g.replay(); print("mm_in_side_stream: OK", flush=True)
    except Exception as e:
        print(f"mm_in_side_stream: FAIL {type(e).__name__} {str(e)[:100]}", flush=True)
elif case == "capturing_api":
    a = torch.randn(128, 128, device=d, dtype=torch.bfloat16); b = torch.randn(128, 128, device=d, dtype=torch.bfloat16)
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            flag = torch.musa.is_current_stream_capturing()
            print("  is_current_stream_capturing() inside capture =", flag, flush=True)
            torch.mm(a, b)
        torch.musa.synchronize(); g.replay(); print("capturing_api: OK", flush=True)
    except Exception as e:
        print(f"capturing_api: FAIL {type(e).__name__} {str(e)[:100]}", flush=True)
