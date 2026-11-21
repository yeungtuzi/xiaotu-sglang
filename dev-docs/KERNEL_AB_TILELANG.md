# Triton → TileLang 算子替换台账（micro-bench 实测，非端到端）

规则（用户口径）：
1. **凡是怀疑的 Triton 算子，都快速做一次 TileLang 替代尝试**，尤其是调用次数多的高频算子；
2. 高频小算子优先考虑**合并成一个 GPU 内循环**，而不是多次 launch；
3. **只有 micro-bench 证明更快**的替换才记录在此，并给出实测依据（形状/配置/TFLOPS/误差）；
4. 端到端数字只作参考，不进本台账。

环境：MUSA S5000（81920 MiB）、torch 2.9.0、torch_musa 2.9.0、Triton 3.2.0、**TileLang 0.1.8+musa.3**。
脚本在 `dev-docs/repro/`，均为自包含、可独立运行。

---

## 1. bf16 GEMM @ MoE 真实形状 —— ✅ TileLang 快 1.76×

脚本：`dev-docs/repro/gemm_ab_musa.py`
形状：M=40960（4096 token × topk 10）、N=1280（本 rank gate+up）、K=2560，共 268.4 GFLOP，NT 布局。
正确性：与 `x.float() @ w.float().T` 对比，各实现的 `max_err` 完全一致（3.906e-03，来自 bf16 累加）。

| 实现 | ms（10 次均值） | TFLOPS |
|---|---:|---:|
| Triton BM128/BN64/BK64 | 5.11 | 52.5 |
| Triton BM128/BN128/BK64 | 5.55 | 48.4 |
| TileLang BM128/BN128/BK64 | 3.96 | 67.8 |
| **TileLang BM128/BN256/BK64** | **2.91** | **92.3** |
| TileLang BM64/BN128/BK64 | 3.75 | 71.6 |

结论：**同形状下 TileLang 最优 92.3 TFLOPS vs Triton 最优 52.5 TFLOPS ⇒ 1.76×**。
TileLang 的关键是 **BN=256**（Triton 在 BN=256 上反而退化）。
⇒ MoE 的 gate/up GEMM 具备直接的 1.7× 替换空间（当前模型内 MoE 实测约 31 TFLOPS，含解包/尺度/对齐开销）。

复现：
```bash
MUSA_VISIBLE_DEVICES=1 python3 dev-docs/repro/gemm_ab_musa.py --dev 0
```

---

## 1b. ★ fp8 GEMM @ 同一 MoE 形状 —— ✅ 比 bf16 TileLang 再快 **2.09×**（194 TFLOPS）

脚本同 `dev-docs/repro/gemm_ab_musa.py`（`bench_tilelang_fp8`），操作数 `float8_e4m3fn`，NT 布局，
形状同上（M=40960, N=1280, K=2560）。fp8 的 `max_err=0`（本组输入取值在 fp8 上精确）。

| 实现 | ms | TFLOPS | 相对 Triton bf16 |
|---|---:|---:|---:|
| Triton bf16（最优） | 5.07 | 53.0 | 1.00× |
| TileLang bf16 BM128/BN256/BK64 | 2.89 | 92.8 | 1.75× |
| **TileLang fp8 BM128/BN256/BK128** | **1.38** | **194.4** | **3.67×** |
| TileLang fp8 BM128/BN128/BK128 | 1.78 | 151.2 | 2.85× |
| TileLang fp8 BM256/BN256/BK128 | 4.12 | 65.2 | 1.23× |

* **fp8 / bf16 = 2.09×**（与"bf16 算力减半"的结论完全一致）；
* 最优 tile：`BM=128, BN=256, BK=128, threads=256, stages=3`；BM 再大（256）反而崩到 65 TFLOPS；
* 与 4096³ 参考（TileLang fp8 256–305 TFLOPS）相比，本形状（N 只有 1280、K 2560）已经能到 194 TFLOPS，
  说明**这个形状值得换成 fp8 计算**。

⇒ 结论（写进实施计划）：**MoE 专家 GEMM 应该走 fp8 计算路径**——
权重 MXFP4 → 精确解包成 E4M3（fp4 的 8 个幅值 0/0.5/1/1.5/2/3/4/6 在 E4M3 里全部精确），
激活按 per-token/128 块量化成 fp8（与模型里 156 个 block-FP8 投影同一套口径），
每 32 个 K 一组的 E8M0 尺度在 **BLOCK_K=32 的累加器上按组乘**（组内 gemm 保持 fp8）。

预期收益：模型内 MoE 现在实测约 31 TFLOPS，若 GEMM 到 194 TFLOPS 量级，
MoE 的 12.95 ms/层有望降到 4–6 ms/层 ⇒ prefill 4096 从 3532 提到 5000+。

---

## 2. MXFP4(W4A16) 解包 + GEMM —— ⏳ 进行中（TileLang 版本尚未编译通过）

脚本：`dev-docs/repro/mxfp4_gemm_ab_musa.py`（同一形状，权重为 E2M1 打包 uint8 + 每 32 个 K 一个 E8M0 尺度）。

现状：
* Triton 侧 kernel 已写好并通过数值校验路径（解包 LUT + 尺度 + `tl.dot`）；
* TileLang 侧在 `T.Parallel` 内做"读打包字节 → 查表/位运算 → 写 shared bf16 tile"时，
  TVM 报 `InternalError: In PrimFunc main variables [n_kk_fused] are used, but are not passed in`
  —— 即 `T.Parallel(bn, bk)` 里用 `kk // 2` / `kk % 2` 这种非仿射索引会被融合成派生变量后越界。

下一步（两条路，任选）：
1. 把解包循环拆成 `T.Parallel(bn, bk//2)`，一次写 `Ws[n, 2*kh]` 与 `Ws[n, 2*kh+1]`；
2. 或者保持"每 32 个 K 一组"的结构，用 `T.copy` 把打包字节搬进 shared uint8，
   再用 `T.Parallel(bn, bk//2)` 解包（避免非仿射索引）。

---

## 3. 待办队列（按"占比 × 预期收益"排序）

| 算子 | 位置 | 现状占比 | 备注 |
|---|---|---|---|
| MoE gate/up + down（含解包） | `fused_moe_triton_kernels.py` | prefill 54% | 第 1 条已证明 GEMM 引擎差 1.76× |
| QSA 稀疏注意力 prefill | `qsa/sparse_attn.py`（Triton） | 12 层 × 15.35 ms | 桶配置已扫过（J23），需换实现 |
| GDN / linear attention | `layers/attention/linear/*`（Triton） | 36 层 × 6.16 ms | 高频小 kernel，可考虑合并 |
| topk_softmax（MoE 路由） | `kernels/ops/moe/*` | 7.2 ms（decode profile） | 每层都调，适合合并成大循环 |

---

## 附：本轮 QSA 桶配置扫描（端到端，仅作参考，不入台账）

`QFNMX_QSA_PREFILL_CFG` 覆盖最大桶（默认 `64,4,2`）：

| 配置 | 4096 prefill tok/s |
|---|---:|
| 默认 `64,4,2` | 3524.7 |
| `128,4,2` | 3564.5 |
| `64,8,2` | 3519.9 |
| `128,8,3` | 3551.1 |

⇒ 在噪声范围内（±1%），说明 QSA prefill 的瓶颈不在这个桶的 tile 上。
