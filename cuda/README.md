# `cuda/` — NVIDIA CUDA 推理后端

本目录集中管理 `xiaotu-sglang` 面向 NVIDIA CUDA 平台的全部硬件优化栈，与 [`musa/`](../musa/README.md) 完全解耦，可独立跟随上游 SGLang（如 `lovedheart/sglang` 或后续 `v1.0+` 插件体系）演进。

## 目录结构

| 子目录 | 目标硬件 | 内容 |
|---|---|---|
| `a100/` | NVIDIA A100 PCIe 40GB (`sm_80`) | `DS4.1-Flash` TP=2 混合推理（Phase 1–4 无损加速：`dspark_superblock.py`、`dspark_draft_lmhead.py`、W-TinyLFU、Context Recall）、`Qwen4-35B-A3B-NVFP4` 单卡优化栈、统一 `TieredSparseKV`（`DS41F 4×1M` / `Qwen4 8×1M`：`tiered_sparse_kv.py`、`sm80_tiered_kv_kernels.cu`、`cpu_tiered_kv_gather.cpp`、`test_tiered_sparse_kv_unit.py`）、可复现运行时镜像 `a100/docker/`（`Dockerfile`、`entrypoint.sh`、`build_a100_image.sh`、`verify_ds41f_cpu_only.py`）、幂等补丁器 `patch_sglang_a100.py`（`119/119 [skip]`）与增量部署脚本 `deploy_a100.py` |
| `sm120/` | NVIDIA RTX PRO 6000 (`sm_120`) | `Qwen3.8-Flash-Next-NVFP4` 整层混合卸载方案、Colab 环境装配脚本与补丁器 `patch_sglang_sm120_hybrid.py` |
| `thor/` | NVIDIA Jetson AGX Thor (`sm_110`) | `Qwen4-35B-A3B-NVFP4` Rowwise FP8 + NVFP4 Draft Head + FlashInfer GDN 优化栈与 `patch_thor_sm110.py` |
| `xiaotu_sglang_cuda/` | 跨 CUDA 架构包骨架 | PEP 621 包入口，预留给未来 SGLang `v1.0+` `sglang.srt.plugins` 迁移 |

## 常用入口与文档

- 协作与部署纪律：[`cuda/AGENTS.md`](AGENTS.md)
- A100 增量同步与校验：`python3 cuda/a100/deploy_a100.py --check`（保留远端 `a100/`、`tools/`、`src/python/...` 目录布局，兼容线上 systemd 服务）
- 跨平台共享补丁与网关：[`common/`](../common/README.md)
- 性能与调优报告：
  - [`dev-docs/A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md`](../dev-docs/A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md)
  - [`dev-docs/A100_DEPLOY_AND_PERF_REPORT.md`](../dev-docs/A100_DEPLOY_AND_PERF_REPORT.md)
  - [`dev-docs/HARDWARE_TUNING_GUIDE.md`](../dev-docs/HARDWARE_TUNING_GUIDE.md)
  - [`dev-docs/XTIER_V025_DS_SPEEDUP_ANALYSIS.md`](../dev-docs/XTIER_V025_DS_SPEEDUP_ANALYSIS.md)
  - [`cuda/a100/SM80_QWEN4_OPTIMIZATION_REPORT.md`](a100/SM80_QWEN4_OPTIMIZATION_REPORT.md)
  - [`cuda/sm120/COLAB_RTX6000_GUIDE.md`](sm120/COLAB_RTX6000_GUIDE.md)
  - [`cuda/thor/SM110_OPTIMIZATION_REPORT.md`](thor/SM110_OPTIMIZATION_REPORT.md)
