# xiaotu-sglang MUSA 开发报告

**主线**：xiaotu-sglang 在 MUSA 上的软件栈开发（格式支持 / 模型移植 / 算子 / 性能）。
**案例**：Qwen3.8-Flash-Next-MXFP4（2×MTT S5000，TP=2）——用于跑通与调优的载体。
**为什么特意选 MXFP4**：DeepSeek 系列已大量使用 FP4 专家权重；我方判断未来推理模型会大量采用 FP4/MXFP4
（显存与带宽收益最大、精度可用分组缩放控制）。因此优先打通 MXFP4 通路，而非只调一个模型——打通后可复用于后续 FP4 模型。

**环境**：worker32093 / 容器 `sgltest` / MUSA_VISIBLE_DEVICES=1,2（TP=2）/ 端口 31004
MTT S5000 80 GB ×2 · driver 5.2.0-server · MUSA 4.3.5 · torch_musa 2.9.0
SGLang 0.5.16-musa（`0.0.0.dev12939+gcf872e688`）
**模型**：48 层（36 GDN 线性注意力 + 12 QSA 稀疏注意力），hidden 2560，24 q / 2 kv head，head_dim 256，
MoE E=512 topk=10，moe_intermediate 640，shared expert 640（bf16），vocab 248320，1 MTP 层。
**量化**：专家 `W4A8_MXFP4_FP8`（group 32）；attn/linear_attn `FP8_PB_WO`；lm_head / shared_expert / hyper_connection / gate / indexer / ple / embed 为 bf16。

---

## 1. 成绩单

| 指标 | 会话初 | 最终 | 提升 | 物理上限 |
|---|---:|---:|---:|---:|
| 单流 decode（512 ctx） | 12.5 | **17.89** tok/s | **+43%** | 26–27 |
| 单流 decode（关 AR，上限验证） | — | **26.98** tok/s | — | — |
| MTP 单流（4K / 8K） | — | **23.40 / 28.00** tok/s | +31% / +57% | — |
| MTP 并发 8 | — | **79.41** tok/s | — | — |
| 纯 decode 并发 192（峰值） | — | **651.6** tok/s | 单流的 36× | 1021（图内） |
| 纯 decode 并发 256 | — | 535.4 tok/s（回落） | — | — |
| prefill 4K / 8K / 10.9K | 1,732 | **3,640 / 4,005 / 4,133** tok/s | **+139%** | — |

目标（prefill >4,000、decode >500）均达成。

---

## 2. 物理下限（先标定，再优化）

| 项 | 实测 | 用途 |
|---|---:|---|
| 每 rank 每步权重读取 | **4.90 GB** | ÷1535 GB/s ⇒ **3.2 ms/token** ⇒ 单流天花板 **≈312 tok/s**（无 AR、无开销的理想） |
| HBM 顺序读 | **1535 GB/s** | 权重流上限 |
| HBM 随机读（16 B） | **202 GB/s** | MoE 分散访问地板 |
| HBM / L2 / L1 延迟 | 290 / 250 / 122 ns | 延迟受限判据 |
| 图内 kernel 固定开销 | **1.39–1.54 µs** | 2834 kernel ⇒ ≥4.3 ms 发射成本 |
| eager 发射 | 3.7 µs（C 循环）/ 17.7 µs（Triton） | 必须走 CUDA 图 |
| MCCL all-reduce（5 KB） | **46 µs/次** | 147 次/步 ⇒ 6.4 ms GPU 时间 + 同步 |

单流实测 55.9 ms/步 = 图内 33 ms + AR 同步与其后开销。

---

## 3. 优化过程（按收益排序）

| # | 动作 | 收益 | 判定依据 |
|---|---|---:|---|
| 1 | **QSA split-K 解码 + 单行 top-k**（`qfnmx_topk_single_row` 31 µs 替代 `fast_topk` 218 µs；packed decode） | **−10.3 ms/步** | 端到端 12.5→? 实测 |
| 2 | **HC gate 融合**（inject kernel 直接输出 `2*sigmoid`，省一次 elementwise） | 17.20→17.31 | 端到端 |
| 3 | **GDN `num_warps=8`** | 17.31→**17.89** | 端到端 |
| 4 | 自研 MXFP4 MoE（gu + dn v3 槽并行 + reduce） | bs=1 优于厂商 | `test_moe.py` |
| 5 | CUDA 全图 decode 路径打通（含 ctypes kernel 可捕获修复） | 必需（否则 17.7 µs/kernel） | 功能 |
| 6 | 图内 profiler（`QFNMX_GRAPH_PROF/PROF_AT/PROF_CAT`） | 诊断能力 | — |

**关键测量口径修正**：`总 tokens / 总时长` 在小 NEW 时被 prefill 严重污染（曾得 375 tok/s，实际纯 decode 651 tok/s，误差 1.7×）。此后统一用「两个 NEW 求边际」。

### 已排除（不再重试）

Triton GEMV（511 GB/s < 厂商 574）· shared-expert FP8（16.30 vs 17.31）· lm_head FP8（±0.06 噪声）·
HC LUT→shared · MoE dn uint4 · MoE dn 2-slot interleave · `QFNMX_HC_INJ_PARTS`（17.10）· `BV=16`（17.22）·
`gc.freeze()+disable()`（649.0 vs 648.8）· `MALLOC_ARENA_MAX=2`（642.0）· MTP+`max-bs=16`（图容量不足，回退 eager，14.7 tok/s）。

---

## 4. 算子缺陷（本机平台）与自研替代

### 4.1 已自研替代且验证正确

| 缺陷 | 现象 | 自研实现 | 结果 |
|---|---|---|---|
| **QSA top-k 选择过慢** | 厂商 `fast_topk` 218 µs/层（2048 预算） | `qfnmx_topk_single_row`（单行、寄存器归并） | **31 µs**，7× |
| **QSA 解码注意力低效** | 逐 block 小 kernel + 冗余 gather | split-K + packed decode Triton kernel | 合计 **−10.3 ms/步** |
| **HC（hyper-connection）多余往返** | inject 输出 2σ 再单独相乘 | inject 直接输出 `2*sigmoid`，尾段融合 | −0.11 ms/步 |
| **MXFP4 专家 GEMM 无专用 kernel** | 通用 dequant+GEMM 需 3 次显存往返 | 自研 `qfnmx_moe.mu`（gu 标量 MXFP4 展开 + dn v3 槽并行） | bs=1 快于厂商；dn 达随机读地板 |

dn 槽并行版实测 47.0 µs / 185 GB/s（v1 49.4 µs / 176 GB/s，数值相对误差 9.5e-08），随机读地板 202 GB/s ⇒ **无提升空间**。

### 4.2 Triton / TileLang / inline asm 限制

| 限制 | 现象 | 规避 |
|---|---|---|
| Triton fp8 + `num_stages≥3` | 非法访存崩溃 | 限制 stages |
| TileLang 非单位步长写 / 整除读 / 片段读改写累加 | `LowerParallelLoop: CanProveEqual(abs(scale),1)` 失败 | 未解决（应改 `T.gemm(clear_accum=False)`） |
| MUSA inline asm 约束 | `=f` / `=r` 均报 "couldn't allocate output register" | `__ldcg`/`ld.global.sys` 不可用 |
| `__mt_bfloat16` 未定义 | 编译失败 | `#include <musa_bf16.h>` |

---

## 5. 发现但**无法自行修复**的缺陷

### 5.1 自研 all-reduce 被平台能力封死（子目标 1 的结论）

* 已移植 `xiaotu-llm` 思路（自写 kernel + 双缓冲 + 单侧同步），但 **kernel 对 peer 显存的普通 store 与 volatile store 都不落地**（读回恒 0，`qfnmx_pv.mu` + `test_peer_vis.py` 可复现）；
* `musaMemcpyPeerAsync` 在**图捕获期被拒**；
* 现有 MCCL：`MCCL_PROTOS=2` 是唯一**数值正确**的配置（46 µs）；`PROTOS=1` 更快（37.6 µs）但**数值错误**（worst_err=5.5）；P2P/通道/缓冲区旋钮 ±1 µs。
* ⇒ **AR 的 24 ms/步无法通过自研消除**，它是单流 17.89 → 26.98 的唯一障碍。

**给厂家的三个可复现问题**：
1. 为什么 kernel 的普通 store 不落到 peer 显存（`dev-docs/repro/ar_cpp/qfnmx_pv.mu`）；
2. 是否存在**可捕获**的 peer-copy API；
3. 在**捕获作用域内**解析流时，`musaMemcpyPeerAsync` 是否可捕获（此前的失败测试用了捕获前的流，"不可捕获"尚未证实）。

### 5.2 其他不可自行修复项

| 缺陷 | 证据 | 影响 |
|---|---|---|
| **GEMM 效率仅 37% 峰值**（574 GB/s / 485 kernel / 8.53 ms） | 图内 profiler 分类预算 | ~3 ms 潜在，需 TileLang 大 tile（本机 TileLang 受阻） |
| **Python 调度器高并发抖动** | 每步 host 时间 291↔1027 ms；`logits_processor` 仅 0.69 ms；`replay` 247 ms/步固定 | 649 vs 1021 tok/s，需引擎架构改造（C++/多进程） |
| **捕获期分配不支持** | 连 `torch.empty(4)` 都失败 | 只能零分配图 |
| **`torch.profiler` 在 bs=192 崩溃服务** | CUDA coredump | 高并发禁用该诊断 |

---

## 6. 正确性

* **C1（确定性）恒为 0.0** ✅；短上下文下 C3（prefill↔decode）为 0.0 ✅（640/768/896 长度）。
* **C2（长度不变性）与长上下文 C3 判 FAIL**，但证据表明**不是回归**：
  * 关闭全部 QSA 优化（`QFNMX_QSA_PACK=0/FAST=0/TOPK1=0`）后数值**逐位相同**（`5.840148687362671`）；
  * C3 随长度退化：896 → 0.0，2047 → 3.62，4095 → 0.50；
  * 该模型是稀疏注意力（block_topk=512 / token_topk=2048），"同位置不同前缀长度 logprob 必须相等"是**稠密注意力**性质，稀疏模型天然不满足。
* ⇒ **ruler 的 C2/长 C3 在此模型上不适用**；正确性以「短上下文 C1/C2/C3 全 0」+ 语义闸门为准。

---

## 7. 改进建议

**给厂家（优先级最高）**
1. 回答 §5.1 三问（peer store / 可捕获 peer-copy）——直接决定单流能否从 17.89 到 26.98；
2. MCCL `PROTOS=1` 的数值错误（37.6 µs 配置算错，等于白送 8 µs/次）；
3. TileLang 在 MUSA 上的 `CanProveEqual(abs(scale),1)` 限制（阻塞所有非单位步长融合 kernel）。

**引擎侧**
4. 把 decode 调度器换 C++ 或按请求分片多进程，消除 192 并发下 ~170 ms/步的 Python 开销（潜在 +57% 吞吐）；
5. 图输入准备零拷贝（本研究已确认不在 `ForwardBatch.init_new`，而在 `ModelRunner.forward` 内部）。

**模型/算子侧**
6. GEMM 用大 tile（TileLang 可行时）从 574 → 900+ GB/s（~3 ms）；
7. MoE gu 从 473 GB/s 提升（~0.9 ms）；dn 已到随机读地板，勿再投入；
8. 放宽稀疏注意力预算时，需配套改 ruler 口径（否则永远 FAIL 且无意义）。

---

## 8. 复现

```bash
# 生产配置
ENVFILE=tools/envs/correct.env ENVS="QFNMX_MOE_KERNEL=1" bash tools/launch.sh <tag> \
  --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer \
  --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192

# MTP（图容量必须 = bs × draft_tokens）
... --cuda-graph-max-bs-decode 40 --speculative-algo NEXTN --speculative-num-steps 4 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 5

# 纯 decode 速率（两 NEW 求边际，剔除 prefill）
bench_concurrent.py 31004 <bs> 512 64 ; bench_concurrent.py 31004 <bs> 512 256
```

**文件索引**：`dev-docs/FINAL_REPORT_2026-11-24.md`（成绩与 ROI）· `dev-docs/JOURNAL.md` J1–J143（逐轮实验）·
`dev-docs/DECODE_PATH_AUDIT.md`（路径审计）· `dev-docs/repro/ar_cpp/*.mu`（AR/MoE/HC/带宽探针）·
`tools/make_chart.py` + `dev-docs/bench_gpu_s5000.svg`（性能图）。

---

## 9. MUSA 5.2.0 + MCCL 2.4.0 升级（2026-11-24，本轮新增）

### 9.1 动机：AR 是延迟问题，不是带宽问题

用 `t = a + bytes/B` 对同一基准（`dev-docs/repro/mccl_bench_thr.c`，单进程双卡、每卡一线程、GPU1/2）
的 5 KB 与 16 MB 两点做拟合：

| 栈 | 固定延迟 **a** | 渐近带宽 **B** |
|---|---:|---:|
| MUSA 4.3.5 + MCCL 2.1.5 | 41.8 µs | 31.0 GB/s |
| MUSA 4.3.10 + MCCL 2.1.10（厂商 training-suite:v2.2.0） | 40.0 µs | 30.9 GB/s |
| **MUSA 5.1.0 + MCCL 2.3.0** | **24.2 µs** | 31.1 GB/s |
| **MUSA 5.2.0 + MCCL 2.4.0** | **24.7 µs** | 31.0 GB/s |

结论：
1. 新 MCCL 把**固定延迟砍掉 42%**（41.8 → 24.7 µs），**带宽四个栈完全一样（31 GB/s）**；
2. 5 KB 消息里纯数据搬运只占 **0.17 µs（0.39%）** ⇒ decode 只吃"延迟改造"的收益；
3. 16 MB 仍要 563 µs；若真走 MTLink（单链路 240 GB/s）应约 **70 µs**，
   **8 倍差距全部来自"MTLink 未被使用"**（需厂商解决，见 §10 遗留问题）。

### 9.2 干净栈的构建（不混用任何旧版本）

镜像 `xiaotu/sglang-musa52:v1`，容器 `sgl52run`，组件：torch **2.11.0.post2+musa5.2.0**、
torch_musa 2.11.0.post2、MUSA Toolkit 5.2.0、MCCL **2.4.0**、muDNN 3.4.0、Triton-MUSA 3.6.0、
sglang-kernel **0.4.2.post2（源码编译）**、TileLang-MUSA 0.1.8+musa.3。

关键构建约束（每条都对应一次实际失败）：
* **PyPI 的 torch 2.11 不能用**：其 `libtorch_python.so` 不再导出
  `_ZN5torch21handle_torch_functionE...`，而 torch_musa 的 `libmusa_python.so.2` 需要它；
  且 torch_musa 硬性要求 `torch>=2.11.0` ⇒ 必须用厂商 torch wheel；
* 厂商 torch 需要 **Intel MKL**（`libmkl_intel_lp64.so.2`）；
* torch_musa 需要 **muDNN 3.4**（`libmudnn.so.3`）；
* **sgl-kernel 要用 MUSA 移植树**（`sgl-merged/sgl-kernel`，`musa_runtime.h`），
  CUDA 树（`cuda_runtime.h`）在纯 MUSA 环境编不过；
* 第三方源码（mutlass / flashinfer）用本机现成副本 + `SGLANG_MUSA_SKIP_THIRD_PARTY=1`。

### 9.3 正确性

| 配置 | ruler C1 | 语义闸门 |
|---|---:|---|
| 非 MTP | **0.0** | 通过（真实源码续写为合法 Python） |
| MTP（NEXTN steps=3/draft=4） | **0.0** | 通过 |

C2/C3 = 6.0631 / 0.0023 / 0.2867 与历次 5.x 运行逐位相同；按 §6 的既有结论，这两项对稀疏注意力不适用。

### 9.4 性能（TP=2，GPU1/2）

**prefill（tok/s）**

| 载荷 | 非 MTP | MTP |
|---:|---:|---:|
| 1K | **2145.0** | 1842.2 |
| 4K | **3328.0** | 3041.0 |
| 16K | **3731.8** | 3448.0 |

**解码（纯解码 tok/s，512 prompt / 128 new / 64 base 边际法）**

| bs | 非 MTP | MTP(draft4) | MTP(draft2) |
|---:|---:|---:|---:|
| 1 | 18.5 | **31.0** | — |
| 4 | 47.6 | 29.9 | — |
| 8 | 66.2 | 102.8 | — |
| 16 | 178.0 | 109.4 | — |
| 32 | 209.8 | 180.3 | — |
| 64 | 337.2 | 225.7 | — |
| 128 | 567.8 | — | 238.3 |
| **192** | **695.6** | — | 289.9 |
| 256 | 578.7 | — | 257.8 |

对比 4.3.5 基线（511.9 / 651.6 / 535.4 @ bs=128/192/256）：**+11% / +6.8% / +8%**；
单流 MTP 从 23.40 → **31.0 tok/s（+33%）**，非 MTP 从 17.89 → 18.5。

### 9.5 本轮推翻的两个旧结论

1. **"bs≥3 必崩"不是引擎 bug**：旧栈是 5.x 运行时 + 从 4.3.5 环境拷来的厂家 `.so`
   （`sgl_kernel`/`mate`/`flash_attn_3`/`tilelang`/`tvm_ffi`），ABI 不匹配造成内存破坏，
   表现为 `repeats can not be negative` / `_assert_async` 边界失败 / 直接挂死且**每次崩法不同**。
   换成全 5.2 原生编译后同一负载直接通过。
2. **"16K prefill 必须 `--chunked-prefill-size 8192`"不成立**：那是同一 ABI 事故的表现；
   `32768` 下 16K 载荷稳定 3731.8 tok/s，且 1K/4K 也比 8192 档更快。

---

## 10. 遗留问题（截至 2026-11-24）

| # | 问题 | 现状 / 影响 | 建议 |
|---|---|---|---|
| 1 | 厂商 pip 源 403（`dl.mthreads.com/repo/api/pypi/pypi/simple`） | 拿不到 5.2 官方 `sglang-kernel` / `MATE` / `TileLang` wheel | 用厂商网络/账号；否则沿用"源码编译 + 可选依赖"方案 |
| 2 | `mate` / `compressed_tensors` / `flash_attn_interface`(FA3) / `deep_gemm` 缺失 | 已改为"缺失即跳过"（`tools/patch_optional_*.py`，均带 `.bak`） | 走多模态/DeepGEMM/biased-grouped-topk 前需补齐 5.2 wheel |
| 3 | MTLink 未承载数据 | 16 MB AR 563 µs（31 GB/s），MTLink 理论 ~70 µs | 需厂商确认 MT2 链路为何不走数据 |
| 4 | kernel 内 AR 未验证 | 5.2 头文件已有 `mcclCommRegister`/`mcclCommWindowRegister`/`mcclWinGetUserPtr`/`mcclGetLsaDevicePointer` | 下一步做 LSA 直写 + ACE reduce，目标把 24.9 µs 再降一个量级 |
| 5 | MTP 大并发退化 | bs≥16 比非 MTP 慢 14%–33% | 按并发自适应（bs≤8 开、否则关） |
| 6 | 并发回落 | bs=256（578.7）< bs=192（695.6） | 查 KV 分页 / 图 bucket / 调度拥塞 |
| 7 | 依赖版本敏感 | `transformers==5.6.0`、`numpy==1.26.4` 为硬约束 | 固化进镜像 |
| 8 | 运行态 | 容器 `sgl52run` 当前为 MTP-draft2（端口 31004，GPU1/2） | 恢复生产切 `/h/run52.sh` |
