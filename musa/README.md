# `musa/` — 摩尔线程 MUSA 推理后端

本目录集中管理 `xiaotu-sglang` 面向摩尔线程 **MTT S5000 (`MP31`)** 与 **MTT M1000 (`MP22`)** 的 SGLang 源码 overlay、算子库、补丁、探针与运维工具，与 [`cuda/`](../cuda/README.md) 解耦。

## 目录结构

| 子目录 | 内容 |
|---|---|
| `src/` | 基于 `sglang-musa` (`0becf8ba8`) 的引擎源码 overlay |
| `tools/` | MUSA 构建、启动、压测、部署脚本及 `tools/csrc/` 原生 `.mu` 算子（含 `build_musa_so.sh`） |
| `patches/` | 对上游 `sglang-musa` 的 diff 与新增实现（含 `musa_graph_alloc/`） |
| `m1000/` | MTT M1000 (`MP22`) overlay 构建、环境配置、`Qwen4-35B-A3B-NVFP4` 启动与单测 |
| `probe/` | 精度、带宽、图捕获、LSA AllReduce 与 kernel 原型探针脚本 |
| `scripts/` | 历史启动、基准与质量检查脚本 |

## 说明

- 协作、环境硬事实、硬件标定与运维纪律见 [`musa/AGENTS.md`](AGENTS.md)。
- 近期优化报告与运行时契约：
  - [`dev-docs/QWEN4_NVFP4_S5000_OPT_REPORT_2026-12-06.md`](../dev-docs/QWEN4_NVFP4_S5000_OPT_REPORT_2026-12-06.md)：S5000 GPU4 原生 `fp8_e4m3`/`fp8_e5m2` Triton Tensor-Core QSA + 自适应 NEXTN MTP 优化报告。
  - [`dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md`](../dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md)：`MTT_S5000` `[128,128]` FP8 Triton 调优配置与 M-aware 回退说明。
  - `musa/tools/qfnmx_cpu_moe.py` 在 `98b56cc` 后已收敛为 5 个部署环境变量并自动激活 CPU 引擎；`5049786` 实现 MoE 权重原地 pin 替换，消除约 `270 GiB` 重复 Host RAM 占用。
- 外部容器构建脚本（`/root/lvllm/repos/tokenz/deploy/engine/build_xiaotu.sh` 与 `xiaotu-builder.sh`）通过 `git archive HEAD musa/... dev-docs/repro/ar_cpp` 提取 MUSA 源码与公共探针 `.mu` 文件，因此 `dev-docs/repro/ar_cpp/` 保留在仓库根目录，[`musa/tools/build_musa_so.sh`](tools/build_musa_so.sh) 同时支持从 `musa/` 与仓库根目录解析源码。
