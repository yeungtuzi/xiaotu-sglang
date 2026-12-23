# AGENTS.md —— `cuda/`（NVIDIA CUDA 后端）

> 仓库根纪律见 [`../AGENTS.md`](../AGENTS.md)，workspace 铁律与错题本见 `/root/lvllm/IRON_RULES.md` 与 `/root/lvllm/USER_QA_LEDGER.md`。本文件只记录 CUDA（A100 SM80 / SM120 / Thor SM110）特有规则。

## 1. 上游基线与解耦原则

- `cuda/` 与 `musa/` 零运行时代码耦合；仅通过 [`../common/patches/`](../common/README.md) 调用 4 个 GPU 无关 SGLang 补丁器。
- `cuda/a100/patch_sglang_a100.py`、`cuda/sm120/patch_sglang_sm120_hybrid.py`、`cuda/thor/patch_thor_sm110.py` 均采用双路径回退解析 `common/patches/`（本地 monorepo）与 `tools/`（远端已部署布局）。
- `cuda/pyproject.toml` + `cuda/xiaotu_sglang_cuda/` 为后续向 SGLang `v1.0+` `sglang.srt.plugins` 迁移的轻量包入口。

## 2. A100 远端部署契约（SSOT）

- 本地 SSOT：`cuda/a100/`。
- 远端生产布局 **必须保持不变**：`cuda/a100/deploy_a100.py` 会将本地 `cuda/a100/*` 映射到远端 `~/lvllm/xiaotu-sglang/a100/*`，将 `common/patches/patch_*.py` 映射到远端 `tools/patch_*.py`，并将 `musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py` 映射到远端 `src/python/...` 与 `sglang/python/sglang/...`，确保远端 systemd 服务 `a100-ds41f-8700.service`（`~/lvllm/xiaotu-sglang/a100/launch_a100_ds41f.sh`）无需修改。
- ⛔ **严禁在未获明确许可时重启、停止、击杀或占用远端 `:8700`（GPU1+GPU2 DS4.1-Flash）及 `:8701`（GPU0 Qwen4）显存**。离线验证一律在 `/tmp/` 隔离目录搭配 `CUDA_VISIBLE_DEVICES=""` 与 `ulimit -c 0` 执行，单条 SSH 命令 ≤90 s。

## 3. 补丁与测试纪律

- 修改 `cuda/a100/patch_sglang_a100.py` 必须保证新旧标记幂等兼容，隔离环境 `--check` 全 `[skip]`（`exit 0`）。
- 涉及 `dspark_*` / `cuda_hybrid_moe` / `deploy_a100.py` 的改动必须先通过 `tests/test_phase{1,2,3,4}_*.py` 全量测试。
- 硬件特化参数（`THREADS`、`SPIN_IDLE_US`、NUMA H2D、显存预算、XTUP v2 等）统一以 [`../dev-docs/HARDWARE_TUNING_GUIDE.md`](../dev-docs/HARDWARE_TUNING_GUIDE.md) 为准。
