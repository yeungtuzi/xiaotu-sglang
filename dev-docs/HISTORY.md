# 历史记录与实验附录

本文件收录不属于当前主线的历史基线、升级过程与已废弃结论，供对照与复现使用。
当前状态与两类验证案例见 [`../README.md`](../README.md)。

---

## 1 历代基线对照（qfn-mxfp4，TP=2）

| 指标 | MUSA 4.3.5 + MCCL 2.1.5 | MUSA 5.2.0 + MCCL 2.4.0（当前） |
|---|---:|---:|
| 单流 decode（非 MTP） | 17.89 tok/s | **18.5 tok/s** |
| 单流 decode 上限（关闭 AR） | 26.98 tok/s | — |
| MTP 单流 decode（4K / 8K） | 23.40 / 28.00 tok/s | 31.0 tok/s（draft4，1K 档） |
| 纯 decode 并发 128 / 192 / 256 | 511.9 / 651.6 / 535.4 tok/s | **567.8 / 695.6 / 578.7** |
| prefill 4K / 8K / 10.9K | 3,640 / 4,005 / 4,133 tok/s | 4K **3,328**、16K **3,731.8** |

> 两代栈的载荷与并发不一一对应，仅作量级对照；4.3.5 的 8K–10.9K 数据在 5.2 栈上未复测。

---

## 2 MUSA 5.2.0 + MCCL 2.4.0 升级（2026-11-24）

### 2.1 动机

单流 decode 每步执行 147 次 all-reduce，消息大小约 5 KB。该尺寸下传输时间可忽略，
耗时由固定延迟主导，因此 MCCL 的小消息延迟直接决定单流吞吐。实测四代栈：

| 栈 | 5 KB AR 延迟 | 渐近带宽 |
|---|---:|---:|
| MUSA 4.3.5 + MCCL 2.1.5 | 42.0 µs | 31.0 GB/s |
| MUSA 4.3.10 + MCCL 2.1.10（厂商 `training-suite:v2.2.0`） | 40.2 µs | 30.9 GB/s |
| MUSA 5.1.0 + MCCL 2.3.0 | 24.4 µs | 31.1 GB/s |
| **MUSA 5.2.0 + MCCL 2.4.0** | **24.9 µs** | 31.0 GB/s |

按 `t = a + bytes/B` 拟合，固定项 `a` 由 41.8 µs 降至 24.2 µs（−41%），带宽 `B` 保持 31 GB/s。
即该升级只改善小消息延迟，不改变大消息传输能力。5 KB 消息中纯数据搬运仅占 0.39%。

### 2.2 镜像与组件

**镜像** `xiaotu/sglang-musa52:v1`；**容器** `sgl52run`（挂载 `/data/models`、`/h`、`/opt/musa52`）。

| 组件 | 版本 | 来源 |
|---|---|---|
| torch | **2.11.0.post2+musa5.2.0** | 厂商 wheel |
| torch_musa | 2.11.0.post2+musa5.2.0 | 同上 |
| MUSA Toolkit | 5.2.0 | `MUSA_SDK_5.2.0_CC3.1_DEB.zip` |
| MCCL | **2.4.0** | 同上（`mccl/install.sh -i --prefix`） |
| muDNN | 3.4.0 | 同上（`mudnn.3.4.0.PH1.tar.gz`） |
| Triton-MUSA | 3.6.0 | 同上（`triton_musa_3.6.0.py310`） |
| sglang-kernel | **0.4.2.post2** | 源码编译（`sgl-merged/sgl-kernel`） |
| TileLang-MUSA | 0.1.8+musa.3 | 与 SDK 5.2 同版本 |
| 引擎 | 本仓库分支（`sgl-musa-0516/python`） | — |

### 2.3 构建约束

1. torch 必须使用厂商 wheel。PyPI 的 torch 2.11 的 `libtorch_python.so` 不再导出
   `_ZN5torch21handle_torch_functionE...`，而 torch_musa 的 `libmusa_python.so.2` 需要该符号；
   同时 torch_musa 要求 `torch >= 2.11.0`，因此唯一可行组合为厂商 wheel。
2. 厂商 torch 依赖 Intel MKL（`libmkl_intel_lp64.so.2`）；本机自 `sgltest` 的 oneAPI 目录
   复制 74 个文件至 `/opt/mkl/lib`。
3. torch_musa 的 `_MUSAC` 依赖 muDNN 3.4（`libmudnn.so.3`），需单独安装 SDK 中的 mudnn 包。
4. sglang-kernel 必须使用 `sgl-merged/sgl-kernel`（`#include <musa_runtime.h>` 的 MUSA 移植版）；
   `sgl-musa-0516/sgl-kernel` 为 CUDA 版，在纯 MUSA 环境无法编译。
5. 第三方依赖无法通过 `git clone` 获取（GitHub 不可达）：使用本机 `mutlass-source` 与
   `vllm-musa-032/third_party/flashinfer`，配合 `SGLANG_MUSA_SKIP_THIRD_PARTY=1`，
   并手动 `ln -s` 至 `build/_deps/{mutlass,flashinfer}`。
6. 依赖版本敏感：`transformers` 固定 5.6.0（5.15 会把本地路径当作 repo id），
   `numpy` 固定 1.26.4（2.x 下 torch numpy 桥不可用）。

### 2.4 启动脚本

容器内 `/h/run52.sh`（非 MTP）、`/h/run52_mtp.sh`（NEXTN steps=3/draft=4）、
`/h/run52_mtp2.sh`（steps=1/draft=2）。关键参数：

```
--tp-size 2 --page-size 64 --disable-radix-cache
--mamba-radix-cache-strategy extra_buffer
--chunked-prefill-size 32768 --cuda-graph-backend-decode full
```

### 2.5 结果

**正确性**：ruler C1 = 0.0（非 MTP 与 MTP 均通过）；语义闸门通过（真实源码续写为合法 Python）。
C2/C3 = 6.0631 / 0.0023 / 0.2867 恒定，按 J143 该两项对稀疏注意力模型不适用；关闭全部 QSA
优化后数值逐位不变。

**prefill（tok/s，TP=2）**

| 载荷 | 非 MTP | MTP |
|---:|---:|---:|
| 1K | **2,145.0** | 1,842.2 |
| 4K | **3,328.0** | 3,041.0 |
| 16K | **3,731.8** | 3,448.0 |

**纯 decode（tok/s，边际法）**

| bs | 非 MTP | MTP (draft4) | MTP (draft2) |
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

### 2.6 已推翻的结论

1. **"并发 bs≥3 必崩"来自 ABI 混用，而非 MCCL 2.4.0**。旧栈（5.x 运行时 + 4.3.5 编译的厂商
   `.so`）在 bs≥3 时出现 `repeats can not be negative`、`_assert_async` 边界失败或挂死；
   全 5.2 原生编译后同一负载直接通过。
2. **"16K prefill 必须 `--chunked-prefill-size 8192`"不成立**。`32768` 下 16K 载荷稳定
   3,731.8 tok/s，1K/4K 亦更快。
3. **AR 是延迟问题而非带宽问题**：5 KB 消息中固定开销占 99.6%，提升带宽无收益。
