# xiaotu-sglang

基于 **SGLang** 的推理引擎 fork（上游 **sglang-musa**），同时支持 **CUDA / MUSA** 两条后端，
并针对摩尔线程 **MTT S5000** 做了 prefill / decode 的专门优化：

- **权重装载**：既可**全驻留 GPU**，也支持 **GPU + CPU 混合** —— 吸收了同作者公开项目
  [Xiaotu-LLM](https://github.com/yeungtuzi/Xiaotu-LLM) 的混合推理与显存管理思路；
- **模型线**：`qfn-mxfp4`（`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，TP=2，全 GPU 计算）与
  `ds41f`（`DeepSeek-V4.1-Flash`，CED 20 层 prefill，单卡 TP=1）；
- **优化面**：融合算子、MXFP4/FP8 反量化、稀疏 MLA、MoE H2D 流水、CUDA 图捕获、冷 prefill / decode 双线。

> 项目约定（含 CED 20 层口径、重启纪律、MUSA 平台注意事项）见 `AGENTS.md`。

## 目标与现状

| 指标 | 目标 | 当前最好（实测） | 备注 |
|---|---:|---:|---|
| prefill | > 4,000 tok/s | **3,731.8 tok/s**（16K 载荷） | 干净 MUSA 5.2 栈，见下文 |
| decode 单流 | > 500 tok/s | **31.0 tok/s**（MTP 开） | 非 MTP 18.5 |
| decode 并发 | > 500 tok/s | **695.6 tok/s**（bs=192） | 非 MTP，纯解码（边际法） |

### ds41f 单卡冷 prefill（TP=1，2026-11-29 结案）

另一条线（`ds41f` = DeepSeek-V4.1-Flash）的单卡 prefill，口径为 `T=8192`、CED 20 层 +
`T=128` SWA 尾层回放、`--disable-radix-cache` 且每条请求断言 `cached_tokens == 0`：

| 版本 | tok/s | e2e | 备注 |
|---|---:|---:|---|
| 修复数值正确性后的真实基线 | 908.5 | 9.02 s | 旧链路有 3 处静默 bug，MoE 输出实际被清零 |
| **纯算法（零额外显存）** | **1,617** | 5.05 s | 已超原定 1,200–1,500 目标 |
| **工程推荐（常驻 2 层）** | **1,682** | 4.84 s | 仍留 ~29 GiB 给 decode + `4×512K` KV |
| 显存极限（常驻 6 层） | 1,739 | 4.71 s | 仅剩 5.6 GiB，不上线 |

思路（按收益排序）：

1. **稀疏 MLA 改 2-pass 零溢出核**：整行索引 gather + flash 分块（`T_CHUNK=2048`）+ online softmax，
   消除原单遍核 128 KB 寄存器溢出，`sparse_mla` 812 → 366 ms；`HB=64` 让单 token 的 64 个 head
   共享候选 KV 行、拼成真张量核 matmul（M=64）——这是最大单点收益。
2. **稠密 FP8 block-[32,32] 换厂商 BF16 `F.linear`**：22–32 TFLOPS 的 Triton GEMM → 1,809 → 158 ms，
   同时绕开 `M<64` 时 `num_stages=3` 的 MUSA IMA。
3. **mHC 算子融合 + 单遍 rsqrt**：724 → 24 ms，峰值显存 −2.68 GiB。
4. **MoE 计算/通信流水重构**：融合 FP8 量化与 SwiGLU clamp（`moe_gemm` 985 → 474 ms）、
   合并散播（`moe_scatter` 362 → 176 ms）、大专家整块 2D GEMM、`T=128` 尾块连续 DMA +
   跨层 chunk-0 预取藏进 Attention。
5. **交错常驻编码器层**：2 层常驻（13.4 GiB）换到 1.68×，同时给 decode 留足空间。

过程中顺带根治 8 个静默正确性 / MUSA IMA bug（词表越界、`int8` 负偏移 LUT 损坏 43% 权重、
`float32` scale 被按低字节零化、稀疏 indexer 0-stride gather、异步 H2D 悬空指针等），
详见 [`dev-docs/MUSA_PERF_PITFALLS.md`](dev-docs/MUSA_PERF_PITFALLS.md) §26–§28。

结案报告：[`dev-docs/DS41F_PREFILL_RESULT_V2.md`](dev-docs/DS41F_PREFILL_RESULT_V2.md)（含逐项对账与回滚 tag）；
更早的过程记录：[`dev-docs/DS41F_PREFILL_RESULT.md`](dev-docs/DS41F_PREFILL_RESULT.md)。

口径：`docs/BENCH_PROTOCOL.md` §2（15K 载荷 + `max_tokens=min_tokens=N` + `ignore_eos` + salt + warmup）。
并发解码表用的是 512 prompt / 128 new / 64 base 的边际法（扣掉 prefill），详见 `dev-docs/JOURNAL.md` J152。

## MUSA 5.2.0 + MCCL 2.4.0 升级（2026-11-24）

**为什么要做**：MCCL 的 5 KB all-reduce 固定延迟是单流 decode 的主要瓶颈之一（147 次/步）。
实测三代栈的 5 KB AR 延迟：

| 栈 | 5 KB AR | 渐近带宽 |
|---|---:|---:|
| MUSA 4.3.5 + MCCL 2.1.5（旧） | 42.0 µs | 31.0 GB/s |
| MUSA 4.3.10 + MCCL 2.1.10（厂商 `training-suite:v2.2.0`） | 40.2 µs | 30.9 GB/s |
| **MUSA 5.1.0 + MCCL 2.3.0** | **24.4 µs** | 31.1 GB/s |
| **MUSA 5.2.0 + MCCL 2.4.0** | **24.9 µs** | 31.0 GB/s |

即**固定延迟 −41%**、带宽几乎不变（`t = a + bytes/B` 拟合：a 41.8→24.2 µs，B 恒定 31 GB/s）。
⇒ 小消息（decode）受益明显，大消息传输没变（MTLink 仍未被使用，见"遗留问题"）。

### 干净镜像（不混用任何旧版本）

**镜像**：`xiaotu/sglang-musa52:v1`；**容器**：`sgl52run`（挂 `/data/models`、`/h`、`/opt/musa52`）。

| 组件 | 版本 | 来源 |
|---|---|---|
| torch | **2.11.0.post2+musa5.2.0** | 厂商 wheel（本机 `/home/mccuseradmin/s5000/`） |
| torch_musa | 2.11.0.post2+musa5.2.0 | 同上 |
| MUSA Toolkit | 5.2.0 | `MUSA_SDK_5.2.0_CC3.1_DEB.zip` |
| MCCL | **2.4.0** | 同上（`mccl/install.sh -i --prefix`） |
| muDNN | 3.4.0 | 同上（`mudnn.3.4.0.PH1.tar.gz` → `<prefix>/mudnn`） |
| Triton-MUSA | 3.6.0 | 同上（`triton_musa_3.6.0.py310`） |
| sglang-kernel | **0.4.2.post2** | **源码编译**（`sgl-merged/sgl-kernel`，见下） |
| TileLang-MUSA | 0.1.8+musa.3 | 与 SDK 5.2 同版本 |
| 引擎 | 本仓库 fork（`sgl-musa-0516/python`） | — |

构建要点（踩过的坑都在这）：

1. **必须用厂商自己的 torch 2.11**：PyPI 的 torch 2.11 `libtorch_python.so` 不再导出
   `_ZN5torch21handle_torch_functionE...`，而 torch_musa 的 `libmusa_python.so.2` 需要它；
   反过来 torch_musa 又硬性要求 `torch >= 2.11.0` ⇒ 只能用厂商 wheel。
2. 厂商 torch 需要 **Intel MKL**（`libmkl_intel_lp64.so.2`）；本机从 sgltest 的 oneAPI 拷 74 个文件到 `/opt/mkl/lib`。
3. torch_musa 的 `_MUSAC` 依赖 **muDNN 3.4**（`libmudnn.so.3`），SDK 里的 mudnn 包必须单独装。
4. **sgl-kernel 必须用 `sgl-merged/sgl-kernel`**（`#include <musa_runtime.h>` 的 MUSA 移植版）；
   `sgl-musa-0516/sgl-kernel` 是 CUDA 版（`cuda_runtime.h`），纯 MUSA 环境编不过。
5. 第三方依赖不能 `git clone`（GitHub 不可达）：用本机 `mutlass-source` + `vllm-musa-032/third_party/flashinfer`，
   并 `SGLANG_MUSA_SKIP_THIRD_PARTY=1` + 手动 `ln -s` 到 `build/_deps/{mutlass,flashinfer}`。

启动脚本（容器内）：`/h/run52.sh`（非 MTP）、`/h/run52_mtp.sh`（NEXTN steps=3/draft=4）、
`/h/run52_mtp2.sh`（steps=1/draft=2）。关键参数：`--tp-size 2 --page-size 64 --disable-radix-cache
--mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 --cuda-graph-backend-decode full`。

### 结果（TP=2，GPU1/2）

**正确性**

| 配置 | ruler C1 | 语义闸门 |
|---|---:|---|
| 非 MTP | **0.0** ✅ | ✅ 真实源码续写为合法 Python |
| MTP | **0.0** ✅ | ✅ 同上 |

（C2/C3 = 6.0631 / 0.0023 / 0.2867 恒定；按 J143 这两个指标对稀疏注意力模型不适用，
关掉全部 QSA 优化后数值逐位不变。）

**prefill（tok/s）**

| 载荷 | 非 MTP | MTP |
|---:|---:|---:|
| 1K | **2145.0** | 1842.2 |
| 4K | **3328.0** | 3041.0 |
| 16K | **3731.8** | 3448.0 |

**解码（纯解码 tok/s，边际法）**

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

结论：
* **MTP 只在 bs=1（和 8）有正收益**：单流 18.5 → **31.0 tok/s（+68%）**，为历史最好；
  bs≥16 后 draft 开销压过收益 ⇒ **大并发必须关 MTP**。
* 非 MTP 峰值仍在 **bs=192 = 695.6 tok/s**（4.3.5 上 651.6，**+6.8%**）；
  bs=128 / 256 分别 567.8 / 578.7（对比 511.9 / 535.4，**+11% / +8%**）。

### 这次升级顺带修掉的"假天花板"

* 旧栈（5.x 运行时 + 4.3.5 编的厂家 `.so`）上**并发 bs≥3 必崩**（`repeats can not be negative` /
  `_assert_async` 边界失败 / 直接挂死）。换成全 5.2 原生编译后同一负载直接通过
  ⇒ **根因是 ABI 混用造成的内存破坏，与 MCCL 2.4.0 无关**。
* 因此也**推翻**了此前"16K prefill 必须 `--chunked-prefill-size 8192`"的结论：
  `32768` 下 16K 载荷稳定 3731.8 tok/s（1K/4K 也更快）。

## 遗留问题

| # | 问题 | 现状 / 影响 | 建议 |
|---|---|---|---|
| 1 | **厂商 pip 源不可达**（`dl.mthreads.com/repo/api/pypi/pypi/simple` 对本机 403） | 拿不到 `sglang-kernel` / `MATE` / `TileLang` 的 5.2 官方 wheel | 用厂商网络/账号；否则继续本仓库的"源码编译 + 可选依赖"方案 |
| 2 | **`mate`/`compressed_tensors`/`flash_attn_interface`(FA3)/`deep_gemm` 未安装** | 已改为"缺失即跳过"（`tools/patch_optional_*.py`，均带 `.bak`） | 若要走多模态 / DeepGEMM / biased-grouped-topk，需补齐对应 5.2 wheel |
| 3 | **MTLink 未被使用** | 16 MB AR 实测 563 µs（31 GB/s），若走 MTLink（240 GB/s）应 ~70 µs；PCIe 5.0 x16 是当前实际通路 | 需厂商确认 MT2 链路为何不承载数据 |
| 4 | **kernel 内 AR（LSA/Window/DevComm）未验证** | 5.2 SDK 的头文件已有 `mcclCommRegister` / `mcclCommWindowRegister` / `mcclWinGetUserPtr` / `mcclGetLsaDevicePointer` | 下一步可做"LSA 直写 + ACE reduce"，目标把 24.9 µs 再降一个量级 |
| 5 | **MTP 大并发退化** | bs≥16 时 MTP 比非 MTP 慢 14%–33% | 按并发自适应开关（bs≤8 开、否则关） |
| 6 | **并发解码仍有回落** | bs=256（578.7）低于 bs=192（695.6） | 查 KV 分页/图 bucket 与调度拥塞 |
| 7 | 依赖版本敏感 | `transformers` 必须 **5.6.0**（5.15 把本地路径当 repo id）、`numpy` 必须 **1.26.4**（2.x 下 torch numpy 桥不可用） | 固化到镜像，勿随手升级 |
| 8 | 当前运行态 | 容器 `sgl52run` 正跑 **MTP-draft2** 配置（GPU1/2，端口 31004） | 恢复生产用 `/h/run52.sh`（非 MTP） |

## 目录

| 路径 | 内容 |
|---|---|
| `dev-docs/JOURNAL.md` | 逐轮实验日志（最新 J149–J152 即本次 5.2 升级全过程） |
| `dev-docs/TECH_REPORT_2026-11-24.md` | 主技术报告（含 §4 "MUSA 5.2 升级" 与遗留问题） |
| `dev-docs/RESEARCH_MCCL_AR_2026-11-23.md` | MCCL/all-reduce 专题：三代栈对比、延迟-带宽分解、`mccl.h` API 清点 |
| `dev-docs/repro/` | 可复现实验脚本（`mccl_bench_thr.c`、`p2p_copy.py`、`h2d_bw.py` 等） |
| `tools/` | 构建/启动/基准脚本（`launch52.sh`、`run52.sh`、`bench_bs.py`、`ruler.py`、`semgate.py`、`patch_optional_*.py`） |
| `AGENTS.md` | 项目章程、环境硬事实、方法纪律、运维纪律 |

## 已确认的硬事实（摘要）

- **硬件不弱**：FP8 峰值 1000 TFLOPS（厂商标称），厂商 fp8 GEMM 实测 **703 TFLOPS**；bf16 GEMM 374–397 TFLOPS；GEMV 满带宽（1,278–1,297 GB/s）。
- **Triton 弱**：`tl.dot` bf16 90–95 TFLOPS、fp8 74 TFLOPS（都发 SQMMA），且 fp8 + `num_stages≥3` 会非法访存。
- **MXFP4→FP8 可无损展开**：LUT 位操作，6,553,600 元素 **0 误差**。
- **图捕获的根因是"捕获期不能分配"**；零分配捕获可用（48 层小算子链 4.36 → 1.50 ms，2.90×）。
- **AR 是延迟问题不是带宽问题**：5 KB 消息里纯搬运只占 0.39%，其余全是固定开销。

## 历史成绩（4.3.5 + MCCL 2.1.5，供对照）

| 指标 | 值 |
|---|---:|
| 单流 decode | 17.89 tok/s（关 AR 上限 26.98） |
| MTP 单流（4K / 8K） | 23.40 / 28.00 tok/s |
| 纯 decode 并发 128 / 192 / 256 | 511.9 / 651.6 / 535.4 tok/s |
| prefill 4K / 8K / 10.9K | 3,640 / 4,005 / 4,133 tok/s |
