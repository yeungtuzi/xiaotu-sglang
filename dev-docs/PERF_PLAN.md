# 性能路线（用户口径，2026-11-21 定）

> 前置条件：先"正确性走通"（prefill+decode 输出正确、长上下文不崩），再动性能。
> 每一步都要：本地 `src/` 改 → git 快照 → `tools/deploy.py` 下发 → 立刻验正确性+速度 → 写 JOURNAL。

## 硬指标

| 项 | 目标 |
|---|---|
| prefill 速度 | **> 4000 tok/s** |
| 计算路径 | **FP8 优先**：不允许把 fp8 / mxfp4 反量化成 bf16 再 GEMM |
| 算子实现 | triton 在 fp8 上慢（尤其小 M），**用自写 TileLang 算子** |
| 已知可达 | S5000 上自写 fp8 算子实测 **680~700 GFlops** 级（卡的理论 fp8 峰值 >1T） |

## 已确认可用的正确性底座（截至 J12）

- PLE short-conv 槽位状态复位修复（`MambaPool.clear_slots` → `_clear_slot_siblings` 调 `reset_slots`）
- MoE tile 配置 `QFNMX_MOE_CFG=16,32,32,1,4,2`（`MIN_M=0` 强制），已用反量化参考验证 rel 5.6e-3
- block-FP8 线性已验证 rel 2e-3（bf16 台阶级）

## 待办（按顺序）

1. 修 QSA 长 prefill 崩溃（1024 token 越界）—— 阻塞一切长上下文测试
2. 端到端正确性：真实源码总结 + DeepSeek 官方 API 核验
3. decode 正确性/速度基线（当前 `--cuda-graph-max-bs-decode 1` 只是探针用，正式要放开）
4. 逐项性能优化（每次一个变量，git 快照 + 立刻验证）：
   - MoE：MXFP4 专家 GEMM 的 fp8/fp4 直算（不反量化）+ TileLang
   - 注意力/GDN 投影：block-FP8 直算 TileLang 内核
   - HC mix / PLE gather：host-offload 与 n-gram 表访问
   - 调度侧：chunked prefill、cuda graph、tp 通信
