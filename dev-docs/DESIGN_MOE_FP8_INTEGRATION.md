# MoE fp8 集成设计（下一步实施用）

目标：把 `dev-docs/repro/moe_fp8_two_stage.py` 里验证过的两段式 fp8 方案接进模型，
替换现在 `fused_experts(..., use_int4_w4a16=True)` 的 MXFP4 专家计算。

## 一、已实测的依据（micro-bench，见 KERNEL_AB_TILELANG.md 2c）

| 阶段 | 配置 | ms/层 | 备注 |
|---|---|---:|---|
| 解包 fp4→fp8（尺度折叠） | bn16/bk2048/lut-uint16 | **2.85**（552 GB/s） | 权重还原 rel=0（无损） |
| 纯 fp8 GEMM | BM128/BN256/BK128 | **1.24**（215 TFLOPS） | 端到端 rel=2.95e-03 |
| 合计 | | **4.10** | 现状 Triton int4：12.95 ms/层 ⇒ **3.16×** |

## 二、数据结构（每层、每 rank）

```
w13_packed [E, 2I, K/2] u8   → w13_fp8 [E, 2I, K] e4m3   (scratch，1.26 GB/层)
w13_scale  [E, 2I, K/32] u8  → m13 [E, 2I] u8（行最大） + col13 [E*2I] f32 = 2^(m-127)
w2_packed  [E, K, I/2]  u8   → w2_fp8  [E, K, I] e4m3
w2_scale   [E, K, I/32] u8   → m2  [E, K] + col2 [E*K] f32
```
* `E=512`，本 rank `I=320`（TP=2 各半），`K=2560`；
* scratch 每层 1.26 GB（w13: 512×640×2560 = 839 MB，w2: 512×2560×320 = 419 MB），
  43 GB 余量足够；**只保留当前层的 scratch**（滚动复用，不常驻 48 层）。

## 三、调用链

1. `Mxfp4MoEMethod.apply` 里加开关 `QFNMX_MOE_FP8=1`：
   * 第一次用到该层：把 `w13/w2` 解包到 fp8 scratch（一次 4.1 ms 级别），缓存 `(fp8, col_scale, m)`；
   * 之后每步直接用 fp8 权重。
2. `fused_experts` 加旁路：`if qfnmx_fp8_enabled(): return qfnmx_moe_fp8(hidden, topk_output, ...)`。

## 四、需要新写的 TileLang kernel（两个）

### (1) gate/up：`A8 [P,K] × W13_fp8[e] → C1 [P, 2I]`
* 分块：`BM=128, BN=256, BK=128`，grid = `(num_blocks_padded, ceil(2I/BN))`；
* 每块从 `expert_ids[pid_m]` 取 expert、从 `sorted_token_ids[pid_m*BM : +BM]` 取行号，
  `A8[row]` 是**动态 gather**（padded 行写 0）；
* epilogue：`C1[i,j] *= a_scale[row_i] * col13[e*2I + n0 + j]`。

### (2) down：`A2 [P,I] × W2_fp8[e] → C2 [P,K]`
* 同结构，N=K=2560；epilogue 再乘 `topk_weights[token]`；
* 输出按 `sorted_token_ids` scatter（或先写 `[P,K]` 再由 torch 做 weighted 求和，
  先做后者，简单且好验证）。

SwiGLU 用 torch 做（`silu(gate)*up`），确保与现有实现逐位一致；
后续再考虑融进 kernel（省一次 1.2 GB 读写）。

## 五、正确性口径（必须先声明）

* 权重侧**无损**（实测 rel=0）；
* 激活侧 fp8 量化 + gemm 累加带来 **rel ≈ 3e-3**（与 156 个 block-FP8 投影同量级）；
* ⇒ 位级因果（`causal_probe` 的 max|diff|=0）**会失效**，闸门改成：
  1. `ruler` C1/C2/C3（自洽性，仍需全 0）；
  2. **语义闸门**：真实源码总结内容正确；
  3. **误差界**：与当前 bf16 路径同 prompt 的输出 logprob 差 ≤ 5e-3，且 top-1 token 一致率 ≥ 99%。

## 六、回退

* 一个 env：`QFNMX_MOE_FP8=0` 回到现有 Triton int4 路径（已验证的正确基线）；
* 代码开关只加在 `Mxfp4MoEMethod.apply` 与 `fused_experts` 两个入口，不扩散。
