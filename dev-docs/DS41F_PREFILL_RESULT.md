# ds41f 单卡 TP=1 prefill 提速 —— 结果汇总（2026-11-29）

**一句话**：把稀疏 MLA 从"逐候选标量 kernel"改成"按索引 gather 整行 + flash 分块 + online softmax"的
Triton kernel 后，`sparse_mla` **3254 ms → 984 ms**（3.31×），端到端 **10.5 s → 8.18 s**，
即 **590.1 → 1002 tok/s（+70%）**，数值与 reference 等价。

## 1. 成绩

| 口径 | tok/s | e2e (T=8192) | 相对交接基线 |
|---|---:|---:|---:|
| 交接基线（本会话开始时） | 590.1 | 13.88 s | — |
| 本会话前半段（旧方向最好） | 824.9 | 9.93 s | +40% |
| **最终（三次独立进程复验）** | **1000.5–1003.5**（中位 ~1002） | **8.16–8.19 s** | **+70%** |

单次最好 7.96 s（1029.2），最差 9.30 s（宿主 load 30+ 时）。
取数方式：`bench_prefill.py --len 8192 --repeat 3~4`，取值用第 2/3 个 warm 请求（**禁止用 `/generate` 校验**，
见 `MUSA_PERF_PITFALLS §20`）。

## 2. 核心改动（唯一真正生效的那一处）

`patches/sparse_mla_kernels_j363.py` 里的 `_banded_sparse_mla_kernel`：

- **一个 program 处理一个 token 的全部 64 个 head**（`HB=64`）——
  MLA 里 64 个 head **共享同一组候选 KV 行**，所以把它们的 query 拼成 `Q[64,512]` 后，
  `Q@K^T` 与 `P@V` 都变成了真正的张量核 matmul（M=64），这是 3.31× 的全部来源。
- 候选窗口 `BW=64` 分块 + online softmax（不落地完整 attention 矩阵）。
- 候选行用 `tl.load` 的索引 gather 一次取整行（1024 B 连续），避免逐元素访问。
- 数值：shadow 模式下与 reference 对比 `acc_max≈5.1e-3`、`acc_mean≈8.3e-5`、
  非有限值数量与 reference **完全一致**（都来自 `lens=0` 的 token）。

> ⚠️ `MUSA_PERF_PITFALLS §13` 曾把"tl.dot 在稀疏 MLA 上没用"写成结论，
> 导致这条路被误列进"已排除勿重试" 20 轮。**§25 已纠正**：`M≤16` 才亏，`HB=64` 是赚的。

## 3. 当前预算（dev_forward ≈ 8.07 s，device 时间）

| 项 | ms | 占比 | 说明 |
|---|---:|---:|---|
| MoE | 3938 | 49% | 其中 `moe_dmawait` 1761 / gemm 640 / expand 320 / scatter 214；**纯拷贝下限 2372 ms**（6.33 GiB/层×20 ÷ 53.1 GiB/s 实测 H2D） |
| MQALayer | 2408 | 30% | `attnbackend` 1071（其中 `sparse_mla` 984）+ 投影 ~1337 |
| **未归因残余** | **1726** | **21%** | GPU 上的活，但落在没有 span 的模块（见下） |
| ~~engram~~ | 217 | — | 已实测排除 |

## 4. 已排除（都是实测，别再重试）

| 假设 | 结果 |
|---|---|
| 加深 MoE DMA 流水 `GPU_PREFILL_DEPTH=3` | **崩**（运行时改、启动前改都崩） |
| 加大 chunk `GPU_PREFILL_CHUNK=128/192/384` | **崩**（只有 64 可用） |
| 整层权重预取（层末 kick） | 慢 8 倍 |
| 整层权重预取（层首 kick） | 更慢（MoE 62 s） |
| band kernel `BW=32` | 崩 |
| `BLOCK_D` 拆分 / 无分支化 / head_block·warps·stages 扫参 | ±6% 内饱和 |
| 跨步 KV 视图 | 只差 4 ms |
| 融合 epilogue | 中性 |
| `index_topk` 降档 | 模型 assert 锁死 |
| engram 是残余大头 | 实测仅 217 ms |
| tail 图回放是残余大头 | `CED_REPLAY=0` 吞吐不变（只把冷启动 60→8 s） |
| **host 是瓶颈** | **实测 host CPU 仅 1.53 s vs device 8.3 s ⇒ 不是**（`XTS_PROF=1` CPU 火焰表） |

## 5. 下一步该看哪里（留给接续者）

残余 1726 ms 是 **GPU 上的活**（host 已排除），最可能在：
- `alt_streams` 上的 `hc_stats` / `moe_routed_quant`（这些 kernel 记在主 stream 的 span 之外）；
- MQALayer 之外的投影（`o_proj` 实测 ≈165 TFLOPS = 44% 峰值，还有空间）；
- MoE 的 `moe_dmawait` 1761 ms —— 但它需要"结构重写"（真正的跨层流水 / 融合 MoE kernel），
  不是调参能解决的，因为这三种参数路线全部崩溃或更慢。

## 6. 复现

```bash
# 服务
docker exec -d sgl52run env CED_REPLAY=1 TAG=jNNN PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh
# 取数
docker exec -d sgl52run bash -c 'cd /h && PYTHONPATH=/opt/py52 python3.10 -u bench_prefill.py \
  --ids /h/ids_20k.json --len 8192 --port 31010 --repeat 4 > /h/probe/qc.log 2>&1'
```
