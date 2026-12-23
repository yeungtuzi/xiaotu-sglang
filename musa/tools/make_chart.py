#!/usr/bin/env python3
"""生成 prefill-vs-prompt / decode-vs-concurrency 的 SVG 图（无第三方依赖）。"""
import math

PREFILL = [(512, 1276.7), (1024, 2064.1), (2048, 2949.1), (4096, 3640.5),
           (8192, 4005.4), (10921, 4133.1)]
# 端到端聚合（NEW=64，含 prefill 与请求建立）
DEC_E2E = [(1, 16.45), (8, 70.40), (32, 177.57), (64, 257.52), (128, 337.56), (192, 370.13)]
# 纯 decode（用 NEW=64 与 NEW=256 两次测量求边际，剔除 prefill）
DEC_MARG = [(1, 17.88), (8, 81.27), (32, 203.17), (64, 318.92), (128, 511.85), (192, 651.60)]

W, H = 1240, 724
FONT = "font-family='DejaVu Sans,Helvetica,Arial,sans-serif'"


def sx_log(v, lo, hi, x0, w):
    return x0 + (math.log2(v) - math.log2(lo)) / (math.log2(hi) - math.log2(lo)) * w


def sy(v, hi, y0, h):
    return y0 + h - v / hi * h


def panel(x0, y0, w, h, title, xlabel, ylabel, xlo, xhi, xticks, yhi, yticks):
    o = [f"<rect x='{x0}' y='{y0}' width='{w}' height='{h}' fill='#fff' stroke='#bbb'/>"]
    for yt in yticks:
        yy = sy(yt, yhi, y0, h)
        o.append(f"<line x1='{x0}' y1='{yy:.1f}' x2='{x0+w}' y2='{yy:.1f}' stroke='#eee'/>")
        o.append(f"<text x='{x0-8}' y='{yy+4:.1f}' font-size='11' text-anchor='end' fill='#555' {FONT}>{yt}</text>")
    for xt in xticks:
        xx = sx_log(xt, xlo, xhi, x0, w)
        o.append(f"<line x1='{xx:.1f}' y1='{y0}' x2='{xx:.1f}' y2='{y0+h}' stroke='#f2f2f2'/>")
        lab = f"{xt//1024}K" if xt >= 1024 else str(xt)
        o.append(f"<text x='{xx:.1f}' y='{y0+h+16}' font-size='11' text-anchor='middle' fill='#555' {FONT}>{lab}</text>")
    o.append(f"<text x='{x0+w/2}' y='{y0+h+38}' font-size='12.5' text-anchor='middle' fill='#222' {FONT}>{xlabel}</text>")
    o.append(f"<text x='{x0-46}' y='{y0+h/2}' font-size='12.5' text-anchor='middle' fill='#222' transform='rotate(-90 {x0-46} {y0+h/2})' {FONT}>{ylabel}</text>")
    o.append(f"<text x='{x0}' y='{y0-10}' font-size='13.5' font-weight='bold' fill='#111' {FONT}>{title}</text>")
    return o


def series(data, xlo, xhi, x0, w, y0, h, yhi, color, dash=""):
    pts = " ".join(f"{sx_log(d[0], xlo, xhi, x0, w):.1f},{sy(d[1], yhi, y0, h):.1f}" for d in data)
    o = [f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.2'"
         + (f" stroke-dasharray='{dash}'" if dash else "") + "/>"]
    for d in data:
        o.append(f"<circle cx='{sx_log(d[0], xlo, xhi, x0, w):.1f}' cy='{sy(d[1], yhi, y0, h):.1f}' r='3.4' fill='{color}'/>")
    return o


svg = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
       f"<rect width='{W}' height='{H}' fill='#fbfbfb'/>",
       f"<text x='28' y='34' font-size='17' font-weight='bold' fill='#111' {FONT}>"
       "Qwen3.8-Flash-Next-MXFP4 on 2x MTT S5000 (TP=2): prefill vs prompt, decode vs concurrency</text>"]

# 左：prefill
x0, y0, w, h = 90, 70, 500, 380
svg += panel(x0, y0, w, h, "Prefill throughput", "prompt length (tokens, log scale)",
             "prefill tok/s", 512, 10921, [512, 1024, 2048, 4096, 8192, 10921],
             4500, [0, 1000, 2000, 3000, 4000])
svg += series(PREFILL, 512, 10921, x0, w, y0, h, 4500, "#1f6fb2")

# 右：decode
x1 = 660
svg += panel(x1, y0, w, h, "Decode throughput vs concurrency", "concurrent requests (log scale)",
             "aggregate decode tok/s", 1, 256, [1, 2, 4, 8, 16, 32, 64, 128, 256],
             700, [0, 100, 200, 300, 400, 500, 600, 700])
svg += series(DEC_E2E, 1, 256, x1, w, y0, h, 700, "#c0392b")
svg += series(DEC_MARG, 1, 256, x1, w, y0, h, 700, "#1f6fb2", dash="6,4")
svg.append(f"<line x1='{x1+34}' y1='{y0+16}' x2='{x1+72}' y2='{y0+16}' stroke='#c0392b' stroke-width='2.2'/>")
svg.append(f"<text x='{x1+80}' y='{y0+20}' font-size='11.5' fill='#222' {FONT}>end-to-end aggregate (incl. prefill)</text>")
svg.append(f"<line x1='{x1+34}' y1='{y0+36}' x2='{x1+72}' y2='{y0+36}' stroke='#1f6fb2' stroke-width='2.2' stroke-dasharray='6,4'/>")
svg.append(f"<text x='{x1+80}' y='{y0+40}' font-size='11.5' fill='#222' {FONT}>pure decode (marginal, prefill removed)</text>")

cap = [
    "硬件: 2x MTT S5000 (80 GB each), TP=2, GPU1/GPU2 经 MTLink 互联 · 单卡 HBM 顺序读实测 1535 GB/s、随机 16 B 202 GB/s、HBM 延迟 ~290 ns",
    "驱动: MTT driver 5.2.0-server (mthreads-gmi 2.4.2) · 软件栈: MUSA 4.3.5, torch_musa 2.9.0 · 推理引擎: SGLang 0.5.16-musa (版本串 0.0.0.dev12939+gcf872e688)",
    "口径: prompt=512 tok、temperature=0、ignore_eos；端到端曲线 NEW=64，纯 decode 曲线 NEW=64/256 求边际；prefill 曲线单请求、输出 8 tok；均取自同一服务实例。",
    "注: 纯 decode 在并发 192 达 651.6 tok/s 且仍在上升；图内 replay 实测 188 ms/步（=1021 tok/s），差值 ~235 ms/步为批次输入准备（ForwardBatch）等图外开销。",
    "注: 两套 MoE kernel（自研标量 MXFP4 / 厂商 grouped-MoE）在全部并发点差异 &lt;3%（噪声内），故图上只画一条 decode 曲线。",
]
for i, line in enumerate(cap):
    esc = line.replace("&", "&amp;").replace("&amp;lt;", "&lt;").replace("<", "&lt;").replace(">", "&gt;")
    svg.append(f"<text x='28' y='{505 + i*24}' font-size='11.5' fill='#333' {FONT}>{esc}</text>")
svg.append("</svg>")

open("dev-docs/bench_gpu_s5000.svg", "w").write("\n".join(svg))
print("wrote dev-docs/bench_gpu_s5000.svg")
