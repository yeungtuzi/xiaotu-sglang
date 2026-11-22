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

---

## 2b. MXFP4 专家的两条 TileLang 尝试：**都不如现有 Triton int4 kernel**（重要负结果）

### 尝试 A：fp8 计算路径（per-32 尺度只能乘在累加器上）

脚本：`dev-docs/repro/moe_fp8_tilelang.py`（权重 fp4→E4M3 精确解包，激活 per-token 量化 fp8，
每 32 个 K 一组把 E8M0 尺度乘到累加器）。

结果（M=40960, N=1280, K=2560，每组 80 行/expert）：

| 配置 | ms | TFLOPS |
|---|---:|---:|
| BM128/BN256/st3 | 33.21 | 8.1 |
| BM128/BN128/st3 | 13.42 | **20.0** |
| BM128/BN256/st4 | 36.50 | 7.4 |
| BM64/BN256/st3/th128 | 45.94 | 5.8 |

⇒ **8–20 TFLOPS**，远低于同形状"普通 fp8 GEMM"的 194 TFLOPS（第 1b 节）。
原因很明确：**尺度粒度是 32，gemm 只能按 BK=32 分组累加**，
每个 K 步都要 `clear(tmp) → gemm(32 宽) → tmp×scale 累加`，fragment 开销把收益全吃掉。
（本该如此：fp8 的 194 TFLOPS 只在"尺度按 128 块"时成立，而本模型的 156 个 block-FP8
投影恰好就是 128 块，所以它们走 fp8 是对的；MXFP4 专家不是。）

### 尝试 B：先用 TileLang 把权重解包成 bf16（尺度可无损折进 bf16），再跑普通 bf16 GEMM

脚本：`dev-docs/repro/mxfp4_unpack_tilelang.py`。

* **数值：`max_err = 0.000e+00`（逐位精确）** —— 证明"2^(s-127) 折进 bf16"是无损的
  （fp4 只有 3 位尾数，bf16 有 8 位指数）；
* **速度：15.46–17.48 ms / 层**，带宽只有 **240–271 GB/s**（一层权重约 629 MB fp4 + 1.26 GB bf16）：

| 配置 | ms/层 | 带宽 |
|---|---:|---:|
| bn128/bk256（LUT 版） | 16.25 | 258 GB/s |
| **bn256/bk128（LUT 版）** | **15.46** | **271 GB/s** |
| bn64/bk512（LUT 版） | 17.48 | 240 GB/s |
| 纯算术 + 每线程 8 字节（更快变体） | 编译失败 | `Check failed: (!need_scalarize_) is false` |

⇒ 解包 15.5 ms/层 + bf16 GEMM 4.3 ms/层 ≈ **19.8 ms/层**，比现在 Triton int4 的
**12.95 ms/层还慢**。要赢，解包必须做到 **≤2 ms/层**（带宽目标 1.9 GB @1.5 TB/s，
当前只跑到 18%），需要：纯算术解码（无 LUT gather）+ 128-bit 向量化写 + 更大 per-thread 粒度。

### 结论（写进实施纪律）

* **MXFP4 专家 GEMM 保持现有 Triton int4 kernel**（~31 TFLOPS）是当前最优；
  fp8 计算路径对本粒度尺度**不成立**，不要再试；
* 唯一还没试出结果的方向是"解包带宽优化到 ~2 ms/层"，收益上限约 **2×**（19.8 → 6.3 ms/层）；
* 相对的，**block-FP8 的 156 个稠密投影、以及注意力类算子**才是 fp8/TileLang 的收益区。

---

## 2c. ★★ 正确的形：**解包(fp4→fp8, 尺度折叠) + 纯 fp8 GEMM(BM128/BN256/BK128)** —— 2.48×

脚本：`dev-docs/repro/moe_fp8_two_stage.py`（`--rows-per-expert 128` 让 block 不跨 expert）

### 关键设计（用户指出的方向）

1. **MXFP4 → FP8 本身无损**：fp4 的 8 个幅值 `0,0.5,1,1.5,2,3,4,6` 在 E4M3 里精确可表示；
   乘 2 的幂只改指数不改尾数 ⇒ 只要不越界，折叠是**逐位精确**的。
2. 折叠基准取**每行（expert×输出通道）的 E8M0 最大值** `m_n`：
   `w_fp8 = fp4幅值 × 2^(s − m_n)`（≤ 6，绝不溢出），
   收尾再把 `2^(m_n − 127)` 乘回输出列（E8M0 偏置 127）、把 per-token 量化尺度乘回输出行。
3. 于是 GEMM 变成**没有任何附加逻辑的纯 fp8 GEMM**，可以吃满 `BM128/BN256/BK128` 那一档；
   解包单独做一遍（纯带宽），避免"每个 M 块重复解包 320 次"。
4. 解包用 **uint16 成对表**（`pair[d][byte]` = 两个 fp8 字节，d = m_n − s ∈ [0,15]），
   一次查表 + 一次 16-bit 存，比两次算术解码快得多。

### 实测（M=40960, N=1280, K=2560, R=128 行/expert）

| 阶段 | 配置 | ms/层 | 备注 |
|---|---|---:|---|
| 解包 | bn64/bk512 | **3.98** | 396 GB/s（读 629 MB fp4 + 写 1.26 GB fp8） |
| 解包 | bn128/bk512 | 4.25 | 370 GB/s |
| 解包 | bn256/bk256 | 4.53 | 347 GB/s |
| **GEMM** | **BM128/BN256/BK128** | **1.24** | **215.8 TFLOPS** |
| GEMM | BM128/BN128/BK128 | 1.79 | 150.3 TFLOPS |
| **两段合计** | | **5.22** | |

### 数值

* **权重还原 `rel = 0.00e+00`（逐位精确）** —— 印证"MXP4→FP8 无损"；
* **GEMM 端到端 `rel = 2.95e-03`** —— 与模型里 156 个 block-FP8 投影的 2e-3 同量级，
  属于"fp8 取值范围"带来的正常偏差（用户口径：不影响最终语义即可）。

### 与现状对比（模型内 MoE 实测 12.95 ms/层）

**12.95 → 5.22 ms/层 = 2.48×**；按 48 层折算，MoE 622 ms → 251 ms，
prefill（4096）**3532 → 约 5200 tok/s**（估算，待集成后实测）。

### 集成要点（下一步）

1. 每层第一次 forward 时用解包 kernel 把 fp4 权重展开成 fp8 到 **scratch**（1.26 GB/层/rank，
   43 GB 余量够；不对所有层常驻）；
2. 激活侧复用现有 per-token/per-128-block fp8 量化；
3. GEMM 用 BM128/BN256/BK128 + 上面那套 epilogue 缩放；
4. ⚠️ 正确性闸门要从"位级因果"改成"**语义闸门 + 误差界**"（rel ~3e-3），
   并把这一条明确写进 JOURNAL，不偷偷放宽。

### 2c 追加：解包参数扫描（bn/bk 影响很大）

| bn/bk | ms/层 | 带宽 |
|---|---:|---:|
| bn128/bk512 | 4.44 | 354 GB/s |
| bn64/bk512 | 3.92 | 401 GB/s |
| bn32/bk1024 | 3.07 | 513 GB/s |
| bn32/bk2048 | 2.90 | 543 GB/s |
| **bn16/bk2048** | **2.85** | **552 GB/s** |

⇒ 取 `bn16 / bk2048`：**解包 2.85 ms + GEMM 1.24 ms = 4.10 ms/层（相对 12.95 ⇒ 3.16×）**。
（更大的 bk=4096 组合在容器里跑到超时，已按 PID 清理；不再往这个方向耗时间。）

---

## 4. MUSA 上缺失的算子/能力，以及我们用 TileLang 补的部分

（这是长期资产：每次踩到 torch/triton 在 MUSA 上缺功能，先记这里，再决定要不要自写。）

| 缺失项 | 现象 | 我们的处理 | 实测 |
|---|---|---|---|
| **float8 的高级索引 / `index_select`** | `IndexMusa not implemented for 'Float8_e4m3fn'`、`IndexSelect unsupported!` | `qfnmx_moe_fp8._build_gather_fp8` + `_gather_rows_fp8`：TileLang 逐元素 1 字节行拷贝，行号自动夹取（可直接吃带哨兵的 `sorted_token_ids`） | **0.35 ms / 771 GB/s，逐位精确**；同任务 bf16 绕行 0.82 ms（还多 335 MB 显存） |
| **uint16 张量** | `SetMUTensorDType Unsupported tensor dtype: UInt16` | 成对表用 `int32` 存 16-bit 打包值，kernel 里 `T.Cast("uint16", ...)` | 解包 2.85 ms（552 GB/s） |
| **Triton 的 fp8 `tl.dot`** | 只有 0.5–3.4 TFLOPS（数值正确） | 见 `BUG_Triton_MUSA_fp8_MMA_2026-11-20.md`，改 TileLang | TileLang fp8 194–215 TFLOPS |
| **`torch.profiler` + 图捕获** | `Can't disable Kineto profiler when it's not running` | 关掉 decode 图捕获再 profile；或改用仓库自带的 `QFNMX_T` CUDA-event 计时 | — |
| **MCCL 的非 Simple 协议** | LL128/COLLNET_LL128/FCX 数值错（自洽检查测不出） | 固定 `MCCL_PROTOS=2` | 见 JOURNAL J20 |

### 用法

```python
from sglang.kernels.ops.moe.qfnmx_moe_fp8 import _gather_rows_fp8

y = _gather_rows_fp8(x_fp8, rows_int32)   # 等价于 x_fp8.index_select(0, rows)
```

### 2d. 融合版解包（K 循环内）v1/v2 —— ❌ 都不可行，收尾结论

两个版本都在 GEMM 的 K 循环里解包（v1 用 float32 fold 表，v2 用 uint8 指数差 + uint16 成对表）：

| 版本 | 配置 | ms | TFLOPS | 数值 |
|---|---|---:|---:|---|
| v1（fold f32） | BM128/BN128/BK128 | 15.24 | **17.6** | rel=2.95e-03 |
| v2（delta u8 + pair 表） | BM128/BN128/BK128 | 19.39 | 13.8 | rel=2.95e-03 |
| v2 | BM128/BN256/BK128 | 18.71 | 14.3 | rel=2.95e-03 |
| v2 | BM128/BN128/BK64 | 16.66 | **16.1** | rel=2.95e-03 |
| 参照：**纯 fp8 GEMM**（无解包） | BM128/BN256/BK128 | 1.24 | **215** | — |

⇒ 融合解包只有 **14–18 TFLOPS，是纯 fp8 的 1/12**。原因不是查表形式（v1→v2 没有改善），
而是 **`T.Parallel` 解包写在 `T.Pipelined` 里会打断软件流水**：每个 K 步 gemm 都要等整块
unpack 写完，双缓冲起不到作用（MUSA 上又必须 `TL_DISABLE_WARP_SPECIALIZED`，无法靠 warp 专门化掩盖）。

### 2e. 结论：**本模型的 MoE 在现有栈上没有可用的 fp8 路径**（两条路都算死了）

| 方案 | 成本/层 | 对比现状（Triton int4 = 12.95 ms/层） |
|---|---|---|
| 每次前向单独解包到 scratch | 解包 2.85 + GEMM 1.24 = **4.10 ms**，但**每层每次 prefill 都要重做**（48 层 ≈ 137 ms，而 4096 token 的 MoE GEMM 仅 ~120 ms） | 不可行（解包比计算贵） |
| 全层 fp8 常驻 | **100 GB**（2.1 GB/层 × 48） | 显存装不下（余量 43 GB） |
| 融合解包（v1/v2） | 536 GFLOP ÷ 16 TFLOPS ≈ **33 ms** | 更慢 |

⇒ 停下这条路（代码保留在 `QFNMX_MOE_FP8` 开关后面，默认关闭），
把力气转到**注意力（QSA 12 层 ×15.35 ms、GDN 36 层 ×6.16 ms）**与 156 个 block-FP8 稠密投影
——它们的尺度粒度是 128，fp8 的 194–215 TFLOPS 才真正吃得下。

## 5. 其它被排除的旋钮（都有实测，别再重复试）

| 开关 | 预期 | 实测 | 结论 |
|---|---|---|---|
| `--enable-single-batch-overlap` | 把 24.5% 的 all-reduce 藏到计算后面 | 3547.6 vs 基线 3532–3562 | ❌ 该开关对本模型/后端无效 |
| `--enable-two-batch-overlap` | 同上 | 要求 `--enable-dp-attention`；单请求无收益 | ❌ |
| `--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1` | 消掉 prefill 的 kernel 发射开销 | 捕获阶段直接失败：**`RuntimeError: QSA CUDA graph state is not initialized`** | ❌ QSA 后端在 MUSA 上只支持 decode 图，不支持 prefill 图 |
| `--chunked-prefill-size 8192`（vs 32768） | 更小分块更省显存/更平滑 | 3555 / 3977 vs 3549 / 3954 | ≈ 无差别（噪声内） |
| MTP `--speculative-num-steps` = 2 / 3 / 5 | 步数越多 decode 越快 | decode 19.88 / **22.52** / 16.19 tok/s | **3 步最优**（5 步接受长度掉到 1–3） |

---

## 6. MCCL all-reduce：把"不稳定/几十 ms"这件事查清楚了（2026-11-21 深夜）

### 6.1 三个实测事实（都在 GPU1/2 上，21 MB ≈ 4096×2560 bf16，与 prefill 每层 AR 同量级）

| 测量 | 结果 |
|---|---|
| 原始 peer copy（`copy_` 跨卡，流水线 8 个在飞） | 21 MB → 0.66 ms = **31.8 GB/s**；336 MB → **35.5 GB/s**（已是平台期） |
| MCCL send / recv（点对点） | 1.39 ms = 15.1 GB/s |
| `MCCL_PROTOS=2`（RING_SIMPLE）all_reduce | 1.00 ms = **20.9 GB/s**（≈ 链路极限的 60%，wire 42 GB/s） |
| `MCCL_PROTOS=0`（**默认**）all_reduce | **8.84 ms = 2.4 GB/s** ← 比链路慢 10 倍，这就是"几十 ms 抖动"的来源 |
| `MCCL_PROTOS=1/4/8`（LL128/COLLNET_LL128/FCX_SIMPLE） | **0.096 ms = 220 GB/s** ← 假快 |

### 6.2 为什么 1/4/8 是"假快"：它们**根本没做归约**

用解析可验证的输入测（`rank0=x, rank1=-x` 应当逐位为 0；`rank0=rank1=x` 应当是 2x）：

```
MCCL_PROTOS=1: 512B/4KB/64KB/512KB/2MB/8MB/20MB 全部 err = max|x|   ← 结果等于本地输入
MCCL_PROTOS=4: 同上
MCCL_PROTOS=8: 同上
MCCL_PROTOS=2: 全部 err = 0.000e+00  PASS
```

两种用例的误差**完全相等**（`err(|sum=0|) == err(|sum=2x|)`），这正是"返回本地 buffer"的特征
（world_size 被当成 1）。这与 J19–J20 观察到的"开 LL128 后总结退化成两个字"完全吻合。

### 6.3 结论（对性能排障的意义）

1. **`MCCL_PROTOS=2` 不是保守选择，而是唯一正确的选择**，而且它已经接近硬件极限：
   21 MB 的 TP=2 all_reduce 至少要搬 2×21 MB，35 GB/s 链路 ⇒ 理论下限 ~1.2 ms，实测 1.00 ms；
2. 本机 `copy_` 的跨卡带宽只有 **35 GB/s**（PCIe Gen4 x16 量级），不是 MTLink 级别；
   拓扑表里 GPUs 之间标的 `MT2` 并不代表可用 MTLink 带宽被用上；
3. 因此"AR 应该非常快"在**这条链路**上不成立：4096 token 的 prefill 每层 2 次 AR（约 96 次/前向）
   ⇒ **AR 固定成本 ~96 ms/次 prefill（约 4%）**，不是之前估的 24.5%
   （24.5% 是在"混合 prefill+decode"的 profile 窗口里算的，占比被污染）；
4. 真要更快只有两条路：**(a)** 修 MCCL 的 LL128（上游问题，会让归约静默失效）；
   **(b)** 自己写 P2P 归约（peer copy 35 GB/s + kernel 内相加，理论 0.7 ms，收益 ~30%），
   但需要处理对称内存与多流，风险中等。

### 6.4 已经落地的防呆

新增 `tools/check_mccl.py`：一条命令即可验证某个 `MCCL_PROTOS` 是否真的在归约
（任何换驱动/换 MCCL 版本后应当先跑它）。已写进本文件顶部的告警。

### 6.5 更正（2026-11-22 00:20）：**本机确实有 MTLink**，我之前的判断是错的

`mthreads-gmi topo -m` 的 **Legend** 里写着：

```
MTx = Topology path that is a bonded set of x MTLinks.
```

而 GPUs 之间全是 **`MT2` = 2 条 bonded MTLink**。`-q` 里那条 `PCIe Gen5 x16`
是**主机侧**链路，不是卡间链路。⇒ 硬件上有 MTLink，且是双链路绑定。

### 6.6 但**所有能走通的软件路径都到不了 MTLink 的速度**（这是新结论）

| 路径 | 21-22 MB 实测 | 说明 |
|---|---:|---|
| MCCL `broadcast`（PROTOS=1，LL128） | 0.098 ms / **224 GB/s** | 看起来到了 MTLink 速度 |
| MCCL `all_reduce`（PROTOS=1/4/8/16） | 0.11–0.15 ms | **数据根本没动**（见下）|
| MCCL `all_reduce`（PROTOS=2，SIMPLE） | 1.0–2.0 ms / 15–22 GB/s | 正确，但只有 MTLink 的 1/10 |
| MCCL `broadcast`（PROTOS=2） | 0.42 ms / 52.7 GB/s | 正确 |
| torch `copy_` 跨卡 | 34.5 GB/s | 也没走满 MTLink |
| `2×broadcast + 本地相加`（PROTOS=2） | 3.2 ms | 正确但比 SIMPLE all_reduce 更慢 |

**LL128 系列不是"reduce 算错"，而是"完全不搬数据"**（这次用重复实验确认）：

```
PROTOS=1 同一进程内重复 3 次：
  all_reduce[0]=1.0 (应 3.0)   broadcast_ar[0]=2.0 (应 3.0)
  —— rank0 的 2×broadcast 结果 = 自己 1.0 + 自己 1.0，说明 broadcast 也没有把
     rank1 的数据搬过来；此前"broadcast correct=True"是因为我只在 rank0 上检查，
     而 rank0 的值本来就是对的。
```

⇒ **LL128/COLLNET/FCX/PROTOS=16 的"快"全部来自"什么都没做"**。这不是可用路径。

### 6.7 结论与建议

1. 硬件有 MTLink（MT2 双链路），但**当前驱动（5.2.0-server）/MCCL 没有可用的快速路径**：
   LL128 系全废，SIMPLE 只有 15–22 GB/s；
2. 因此 TP=2 的 AR 目前只能停在 ~1–2 ms / 21 MB；这也解释了实测里
   `PROTOS=2` 有 1.0 ↔ 2.0 ms 的**成倍跳动**（同一尺寸不同进程/上下文）；
3. 值得向上游（摩尔线程）报两条：
   * **LL128 / COLLNET_LL128 / FCX_SIMPLE 在本机不搬运任何数据**（附 `tools/check_mccl.py`）；
   * **torch_musa 的跨卡 `copy_` 只跑到 34.5 GB/s**，远低于 MT2 的能力（224 GB/s 量级）；
4. 想真正吃满 MTLink，只能自己写 transport（TileLang 直接读写对端显存）——
   但 TileLang 的 launch 适配器会校验 `device_id`（`kernel main input Dst device_id
   expected 0, but got 1`），需要绕过（raw pointer 绑定/IPC handle），属于中等工程量。

### 6.8 自写 transport 的实测结论（2026-11-22 00:40）：**不可行**，收回 6.7 的乐观估计

| 步骤 | 结果 |
|---|---|
| 绕过 TileLang `device_id` 校验 | ✅ `execution_backend="cython"` 可行 |
| peer 访问前提 | 必须显式 `musaDeviceEnablePeerAccess(1, flags)`（ctypes 调 `libmusart.so`），否则 illegal access |
| flags 0x00/0x01/0x02/0x03/0x04 全试 | **带宽完全一致**：0→1 27.9–28.2 GB/s，1→0 35.1–35.5 GB/s |
| 同卡 kernel 拷贝（对照） | 253–263 GB/s |
| MCCL SIMPLE all-reduce | 21 GB/s 有效 / **42 GB/s wire** |

⇒ 用户态 kernel 的跨卡访问只有 PCIe 级带宽，**比 MCCL SIMPLE 还慢**；
"MTLink 224 GB/s"那个数字来自 LL128 的假路径，不能作数。自写 transport 到此为止。

### 7. 投机解码（MTP）的可调空间：已封闭

| 旋钮 | 结果 |
|---|---|
| `--speculative-eagle-topk` | **只能是 1**：`QwenSparseMultiStepDraftBackend.__init__` 显式
`raise NotImplementedError("Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1")` |
| `--speculative-num-steps` | 2 → decode **19.88**；**3 → 22.52（最优）**；5 → 16.19 tok/s |
| `--speculative-num-draft-tokens` | 与 steps 绑定（topk=1 时 = steps+1） |
| `--speculative-adaptive` | ❌ 本移植缺 `config_bag(spec)` 初始化（`[QFNMX] config_bag(spec) 缺失`），
`init_all_cuda_graphs` 直接抛异常 ⇒ 未移植功能 |

⇒ 最终两档配置：
* **prefill 优先**：不开投機，4096 = 3.5–3.6k、8192 = 4.0k tok/s，decode 12.3–12.6；
* **decode 优先**：`--speculative-algo NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4`，decode 22.5–23.2 tok/s，prefill −7.6%。


### 8. 验收清单（2026-11-22 增补，来自 MTP 翻车）

任何会改变执行路径的改动/档位，交付前必须同时满足：

1. `tools/ruler.py` C1/C2/C3 全 0（同配置内自洽）；
2. **语义闸门**：真实源码总结内容正确；
3. **跨配置逐字 A/B**：与"已验证基线"在同一 prompt、`temperature=0`、同一 `max_new_tokens` 下
   比对输出 md5，必须**逐字一致**（MTP 档位就是在这一步暴露的：从第一个 token 就分叉）；
4. 速度用 `tools/bench.py` 官方口径（预热 2 + 5 次去最高最低）。

**分级（2026-11-22 增补）**：
* 改变**同一执行路径**的改动（换 kernel、融合算子）⇒ 必须与基线**逐字一致**；
* 改变**批量形状/并行策略**的档位（MTP、投机、不同 bs）⇒ bf16 数值本就会变，
  要求 `ruler 三闸门 + 语义闸门 + 加速比合理`，**不要求**逐字一致。
