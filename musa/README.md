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
- 外部容器构建脚本（`/root/lvllm/repos/tokenz/deploy/engine/build_xiaotu.sh` 与 `xiaotu-builder.sh`）通过 `git archive HEAD musa/... dev-docs/repro/ar_cpp` 提取 MUSA 源码与公共探针 `.mu` 文件，因此 `dev-docs/repro/ar_cpp/` 保留在仓库根目录，[`musa/tools/build_musa_so.sh`](tools/build_musa_so.sh) 同时支持从 `musa/` 与仓库根目录解析源码。
