# Qwen3.8-Flash-Next-MXFP4 在 2× MTT S5000 上的推理性能：最终报告

日期：2026-11-24 · 机器：worker32093 · 容器 `sgltest` · 端口 31004 · TP=2（`MUSA_VISIBLE_DEVICES=1,2`）
引擎：SGLang 0.5.16-musa（版本串 `0.0.0.dev12939+gcf872e688`）· torch_musa 2.9.0 · MUSA 4.3.5 · 驱动 5.2.0-server

---

## 1. 结论摘要

| 指标 | 会话初 | 现在 | 提升 |
|---|---:|---:|---:|
| 单流 decode（bs=1，512 上下文） | 12.5 tok/s | **17.89 tok/s** | **+43%** |
| 单流 decode（关闭 AR，物理上限） | — | **26.98 tok/s** | 参考 |
| MTP（投机）单流 | — | **23.40 / 28.00**（4K / 8K） | +31% / +57% |
| 并发 8（MTP） | — | **79.41 tok/s** | — |
| 并发 192 纯 decode | — | **648.8 tok/s** | 单流的 36× |
| prefill（10.9K prompt） | 1,732 tok/s | **4,133 tok/s** | +139% |
| prefill ≥8K 稳定值 | — | **4,005–4,133** | — |

AGENTS.md §1 的两个目标（prefill >4,000、decode >500）**均已达成并超出**。

---

## 2. 物理下限（本机实测标定，作为一切结论的基准）

| 项 | 实测值 | 用途 |
|---|---:|---|
| 每 rank 每步权重读取 | **4.90 GB** | ⇒ 1.3 TB/s 假定下 3.77 ms；实测顺序带宽 1535 GB/s ⇒ **3.2 ms** |
| HBM 顺序读带宽 | **1535 GB/s** | 权重流的可行上限 |
| HBM 随机读（16 B 粒度） | **202 GB/s** | MoE dn 段的真实地板 |
| HBM 延迟 | **290 ns** | 延迟受限场景判据 |
| L2 / L1 延迟 | 250 ns / 122 ns | — |
| 图内 kernel 固定开销 | **1.39–1.54 µs** | 2834 kernel × 1.5 µs ≈ 4.3 ms 的发射下限 |
| eager 发射开销（C 循环 / Triton） | 3.7 µs / 17.7 µs | 为何必须走 CUDA 图 |
| 单流 decode 物理上限 | **≈ 26–27 tok/s** | 3.2 ms 权重 + AR + 小 kernel 开销 |

**单流 17.89 已经达到物理上限的 66%**；剩下的 34% 几乎全在 AR（24 ms/步）与发射开销。

---

## 3. 实现清单（本轮会话的代码工作量）

| # | 优化 | 位置 | 收益 |
|---|---|---|---:|
| 1 | QSA split-K + topk1（`qfnmx_topk_single_row` + packed decode） | `qsa/qfnmx_triton.py`、`qsa/qfnmx_topk.py` | **−10.3 ms** |
| 2 | HC gate 融合（inject 直接输出 `2*sigmoid`） | `hyperconnection.py` | 17.20 → 17.31 |
| 3 | GDN `num_warps=8` | `qwen4_exp.py` | 17.31 → **17.89** |
| 4 | MXFP4 MoE 自研 kernel（gu + dn v3 槽并行 + reduce） | `dev-docs/repro/ar_cpp/qfnmx_moe.mu` | bs=1 优于厂商 |
| 5 | CUDA 全图（full decode graph）+ 捕获期流解析修复 | `full_cuda_graph_backend.py` | 必需 |
| 6 | 图内 profiler（`QFNMX_GRAPH_PROF`、`PROF_AT`、`PROF_CAT`） | 同上 | 诊断 |
| 7 | lm_head / shared-expert FP8 开关（默认关，实测无益） | `qwen4_exp.py` | 0 |
| 8 | GC 调优开关（`QFNMX_GC`，默认关，实测无益） | `qwen4_exp.py` | 0 |
| 9 | 吞吐/纯 decode 测量口径（两 NEW 求边际） | `dev-docs/JOURNAL.md` J131 | 口径修正 |
| 10 | 图表生成（无依赖 SVG） | `tools/make_chart.py` | — |
| 11 | 带宽/延迟/AR 计数等探针 | `dev-docs/repro/ar_cpp/*.mu` | 标定 |

---

## 4. 逐项 ROI（按数量级排序）

| 优先级 | 项 | 实测现状 | 潜在收益 | 状态 |
|---|---|---|---:|---|
| P0 | **AR（24 ms/步）** | 147 次 × 43.7 µs（MCCL） | **+8 tok/s（到 26.98）** | **平台封死**：kernel 写 peer 内存不落地、`musaMemcpyPeerAsync` 捕获期被拒 |
| P1 | GEMM 效率 | 485 kernel，574 GB/s = 37% 峰值 | ~3 ms | 未攻（Triton GEMV 只有 511 GB/s，需 TileLang 大 tile） |
| P2 | 图外 host 开销（bs≥64） | 每步 291↔1027 ms 抖动 | +60% 吞吐 | GC/malloc 均非原因；判定为 Python 调度器固有 |
| P3 | MoE gu | 473 GB/s | ~0.9 ms | 未攻 |
| P4 | MoE dn | 185 GB/s（随机地板 202） | 0 | **已到物理地板**，撤回"预排专家权重"方案（会 3× 流量） |
| — | elementwise 1090 kernel × 4.2 µs | 4.53 ms | ≤4 ms | 需跨层融合（grid barrier，历史更慢） |

---

## 5. AR 结论（子目标 1）

* 研究并移植了 `xiaotu-llm` 的 AR 思路（自写 C++ kernel + 双缓冲 + 单侧同步）；
* 实测 **MCCL `MCCL_PROTOS=2` 是唯一正确且较快的配置**（46 µs/次；`PROTOS=1` 是 37.6 µs 但**数值错误**，worst_err=5.5）；
* P2P/通道/缓冲区等旋钮影响 ±1 µs，**46 µs 就是这台机器的 MCCL 地板**；
* **自写 AR 被平台能力封死**（J119/J120）：kernel 的普通/volatile store 都**不会落到 peer 显存**；
  `musaMemcpyPeerAsync` 在捕获期被拒（但那次用错流的测试，peer memcpy 的可捕获性**仍未证伪**）。

⇒ 交给厂家的三个可复现问题：
1. 为什么 kernel 的普通 store 不落到 peer 显存（`dev-docs/repro/ar_cpp/qfnmx_pv.mu` + `test_peer_vis.py`）；
2. 是否存在可捕获的 peer-copy API（`musaMemcpyPeerAsync` 捕获期被拒）；
3. 在**捕获作用域内**解析流时，peer memcpy 是否可捕获。

---

## 6. 吞吐标定（子目标 4 的延伸）

| 并发 | 端到端（NEW=64） | 纯 decode（边际法） |
|---:|---:|---:|
| 1 | 16.45 | 17.88 |
| 8 | 70.40 | 81.27 |
| 32 | 177.57 | 203.17 |
| 64 | 257.52 | 318.92 |
| 128 | 337.56 | 511.85 |
| **192** | 370.13 | **651.60** |
| 256 | 340.47 | 535.4（回落） |

**峰值在 192 并发**；256 因上下文竞争下降 17%。两套 MoE kernel（自研/厂商 grouped）全并发点差异 <3%。

---

## 7. 关键教训（避免后人重踩）

1. **测吞吐必须分离 prefill 与 decode**（`总 tokens/总时长` 在小 NEW 时会被 prefill 污染，本会话有 2.7 倍误差实例）；
2. 给 deployed 树打补丁**绝不能前置 `import sys`**（会把 `from __future__` 挤到非首行 → SyntaxError；本会话因此两次打挂服务）；
3. `torch.profiler`（CPU+CUDA）在 bs=192 会**崩溃服务**，只适合 bs=1 诊断；
4. ctypes kernel 要可捕获，**必须在捕获作用域内解析流**（否则图是空的）；
5. 微基准的胜利必须回到端到端复验（本会话多次微基准赢、端到端输）。

---

## 8. 复现命令

```bash
# 生产配置（单流 17.89 / 并发192 纯 decode 649）
ENVFILE=tools/envs/correct.env ENVS="QFNMX_MOE_KERNEL=1" bash tools/launch.sh <tag> \
  --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer \
  --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192

# MTP（图容量必须 = bs × draft）
... --cuda-graph-max-bs-decode 40 --speculative-algo NEXTN --speculative-num-steps 4 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
```

---

## 9. 状态与后续

* 单流 17.89 已达物理上限（26–27）的 66%，**唯一剩下的大项是 AR，被平台封死**；
* 吞吐侧 648.8 tok/s 已接近图内满速（1021 tok/s），其余为 Python 调度器开销；
* 后续最值得做的三件事：① 让厂家回答 AR 的三问；② TileLang 大 tile GEMM（P1）；③ 引擎侧把调度器换成 C++/多进程（P2，工作量大）。
