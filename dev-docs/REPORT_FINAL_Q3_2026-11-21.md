# Qwen3.8-Flash-Next-MXFP4 @ MUSA S5000（TP=2）最终报告

日期：2026-11-21 · 基线提交：见文末 git 清单 · 工作树：`repos/xiaotu-sglang`

## 1. 交付物

| 项 | 内容 |
|---|---|
| **正确基线** | `tools/envs/correct.env`（固定 MoE tile 配置与 MCCL 协议）；`ruler` C1/C2/C3 全 0；语义闸门通过 |
| **prefill** | 4096 → **3548.7 tok/s**，8192 → **3953.6 tok/s**，1700 → 2645.0 tok/s（相对会话起点 1710 ⇒ **2.08×**） |
| **decode** | 默认 12.5 tok/s；**开 MTP 3 步 → 22.5–23.2 tok/s（1.8×）** |
| MTP | 从"被阻塞"变为可用档位（draft 侧 QSA 多步后端补上构造点） |
| 台账 | `dev-docs/KERNEL_AB_TILELANG.md`（含"MUSA 缺失算子清单"与所有被否定的方向） |
| 复现脚本 | `dev-docs/repro/*.py`（GEMM A/B、MoE 融合解包 v1/v2、fp8 gather、真实对齐校验…） |

## 2. 正确性口径（三闸门 + 语义）

1. `tools/ruler.py`：C1 确定性、C2 因果、C3 prefill↔decode 一致性 → **全 0**；
2. `probe/causal_probe.py`：前缀位级一致；
3. **语义闸门**：把真实 sglang 源码（4294 token）交给服务总结，人工核验要点正确。

> 教训：MCCL 协议（LL128/COLLNET/FCX）与 MoE tile 配置都能通过 1、2 但**语义错**，
> 所以任何影响数值的改动都必须过闸门 3。

## 3. 优化路径（每一步都有 git 快照 + 即时验证）

| 步骤 | 改动 | prefill | 结论 |
|---|---|---|---|
| 起点 | 仅重编译/跑通 | 1710 | — |
| v1 | MoE tile 配置定量（`128,32,32,4,8,2` + `MIN_M=32`） | 3543 | ✅ 也是**正确性**前提 |
| v2 | 回退 LL128（数值错，语义退化） | 4460→3532 | ❌ 记录为反例 |
| v3–v5 | MTP 加载修复（draft 架构分支/quant/后端）、index-share 移植 | 3524 | ✅ 帧架 |
| v6–v9 | Triton↔TileLang GEMM A/B、fp8 194–215 TFLOPS、MoE fp8 设计 | — | ✅ 知识 |
| v10–v14 | MoE fp8 三条路（常驻/每层解包/融合解包） | — | ❌ **全部否决**（见台账 2e） |
| v13 | 自写 TileLang fp8 行 gather（补 MUSA 缺口） | — | ✅ 0.35 ms/771 GB/s |
| v16 | **MTP 打通**（draft QSA 多步后端） | 3279（−7.6%） | ✅ decode **1.8×** |

## 4. 时间去哪了（prefill，kernel 级）

| 项 | 占比 | 状态 |
|---|---:|---|
| MCCL all-reduce（Simple，唯一正确协议） | 24.5% | 换协议=数值错；重叠开关实测无效 ⇒ **硬底** |
| MoE（bf16 vendor GEMM，int4 展开） | 22% | fp8 三条路已否决 ⇒ 栈上限 |
| 156 个 block-FP8 投影 | 3.8% | **已确认走 fp8 tensor core** |
| QSA/GDN 注意力 | ~7% | 待做（TileLang 候选） |
| glue（`aten::cat/div/mul/sigmoid`） | ~9% | 可融合，收益有限 |
| 其它 bf16 GEMM（384_64x16 / 128_32x128） | 9.8% | 形状未归因完 |

## 5. 明确未做（后续会话可直接接手）

1. 两个特殊形状 bf16 GEMM 的归因与替换（`QFNMX_PROF_SHAPES=1` 已就绪）；
2. GDN short-conv 的 `cat([state,x])`（7.1 ms）+ 逐元素 glue 融合；
3. QSA prefill 的 CUDA graph 支持（MUSA 上 `QSA CUDA graph state is not initialized`）；
4. MoE 的真正加速只能等 MUSA 上出现"per-32 尺度可用 tensor core"或 Triton fp8 修复。

## 6. git 里程碑

`b0-correct-baseline` → `v1-prefill-3543` → `v2-ll128-reverted` → `v3-mtp-load-fixed` →
`v4-perf-report` → `v5-mtp-indexshare` → `v6-kernel-ab` → `v7-fp8-bench` → `v8-moe-negative` →
`v9-moe-fp8-solution` → `v10-moe-fp8-design` → `v11-moe-fp8-wip` → `v12-moe-fp8-identity` →
`v13-fp8-gather` → `v14-moe-fp8-closed` → `v15-consolidated` → **`v16-mtp-enabled`**
