# Decode P1 测定：FP8 GEMV、`xiaotu_moe` 变体、计时开销（2026-11-30）

> 口径：单卡 `GPU1`（`sgl52run`，端口 31010），`dec10` 服务配置（`OVERLAP_SHARED_EXPERTS=0`、
> `HOT_EXPERTS_PER_LAYER=0`、无 speculative）；`GPU2` 只用于离线 microbench。基线复核：
> `[BS1] wall=2.732 s / 32 tok`、`[BS4] wall=4.046 s / 128 tok`（`DECODE_TIMING=1`），
> `[ACC]` 输出 `' Paris. The population is 2.1 million...'`，KV `full_token=3,153,664`。

## 1. 结论摘要

1. **P1「真 FP8 block-32 decode GEMV」在本机不成立**（实测）：现有 Triton 核只有 30–420 GB/s，
   被 BF16 缓存 + 厂商 `F.linear`（1,400 GB/s 级）全面碾压；理论上 FP8 只省一半字节，
   但需要 ≥1,200 GB/s 的实现才能兑现，而 Triton-MUSA 标量路径达不到。
2. **P1「`xiaotu_moe` 预编译变体」收益在噪声内**（实测）：7 个变体在真实 ds41f 形状下
   `T=1: 176–184 us`、`T=4: 507–638 us`、`T=16: 1.82–2.16 ms`，最优与当前默认的差 ≤1%。
3. **关闭 `DECODE_TIMING` 有 6–9% 的确定收益**（实测）：`[BS1] 2.732→2.508 s`、`[BS4] 4.046→3.818 s`。
   计时器本身（每 8 token 打印、逐层累加）计入关键路径。
4. **结构性结论**：`ds41f` 混合解码是「GPU 单层 → CPU routed MoE → 下一层」的严格串行链，
   `[eng-t]` 实测每层 `pre≈0.95 + call≈0.78 + post≈0.05 ms`，MoE 占 87–89% 步时。
   目标 `bs=1 ≤20 ms`、`bs=4 ≤26.7 ms` 需要「每步产出多 token」（MTP）或 routed MoE 上 GPU，
   单纯 kernel 级微调无法到达。

## 2. FP8 GEMV：两个实现，都被 BF16 缓存击败

形状取自 `layers.0` 实测（`safetensors` 头）：`wq_a [1280,5120]`、`wq_b [32768,1280]`、
`wo_a [8192,4096]`、`wo_b [5120,8192]`、`shared.w2 [5120,2304]`，权重 FP8 E4M3 + block-[32,32] 缩放。

| 实现 | 生成方式 | 最好一档 | 带宽 | 相对 BF16 缓存 |
|---|---|---|---:|---:|
| `_fp8_blk32_gemv_*`（生产 `FAST_FP8_GEMV=1`） | 每元素加载一次 scale | `wq_b` M=1 100.1 us | 419 GB/s | **0.52×** |
| 同上的 v2（scale 按 32-block 提升） | `probe/fp8_gemv_v2.py` | `wq_b` M=1 48.5 us | 864 GB/s | **1.06×** |
| BF16 缓存 + `F.linear`（生产 `FAST_BLK32_CACHE_BF16=1`） | — | `wq_b` M=1 51.4 us | ~1,600 GB/s | 1.00× |

v2 只在 `n=32768`（`wq_b`）追平，其余形状仍慢 3–6×，且需要额外寄存器导致 `BN` 受限；
结论是 Triton-MUSA 上「1 字节权重 + 逐元素反量化」的访存效率压不过厂商 BF16 GEMM，
**FP8 路线的收益（理论 −4.4 ms/step、释放 ~10.7 GiB）无法兑现**，故生产保持
`FAST_BLK32_CACHE_BF16=1`，不切 `FAST_FP8_GEMV`。

## 3. `xiaotu_moe` 变体：全部在同一平台期

合成引擎（真实形状 `E=384, H=5120, I=2304, top_k=6`，`XIAOTU_MOE_THREADS=128`，
`probe/moe_variant_bench.py`），`cpu_prefill` 单层耗时：

| 变体 | `T=1` | `T=4` | `T=16` |
|---|---:|---:|---:|
| `avx512_bf16_vbmi_mr4nr4`（当前） | **176 us** | 509 us | 1.82 ms |
| `avx512_bf16_vbmi` | 184 | 513 | 1.88 |
| `avx512_bf16` | 181 | 513 | 1.89 |
| `avx512_bf16_vbmi_pf` | 184 | 557 | 1.86 |
| `avx512_bf16_vbmi_pf4` | 181 | 638 | 2.16 |
| `avx512_bf16_vbmi_pf16` | 179 | **507** | 1.87 |
| `avx512_bf16_vbmi_pf32` | 181 | 563 | 1.89 |

平台期说明瓶颈在内存带宽（384 专家 × 6 活跃的 gather 带宽），不在指令选择。
生产每层 `call≈0.78 ms`（bs=4）与合成 `T=4 0.507 ms` 的差是 D2H + 同步 + NumPy 打包开销，
换变体不能消除。

## 4. 计时开销与逐层预算

- `DECODE_TIMING=0`：`[BS1] 11.71 → 12.76 eff_tps`、`[BS4] 31.64 → 33.52 agg_tps`。
  该开关已改为生产默认（`/h/probe/xts_env`）。
- `[eng-t]`（`bs=4`，`DECODE_TIMING=1`）：`pre=0.94–1.04`（其中 `sync=0.91–1.02`）、
  `call=0.75–0.89`、`post=0.05`，`moe40=71–74 ms`，`step=79.5–86 ms`。
  ⇒ 每层 1.8 ms 中约 1.0 ms 是在等 GPU 把该层 routing 结果落盘（GPU→CPU 依赖点），
  0.78 ms 是 CPU 专家 GEMM，两者严格串行。
- 推论：`bs=1` 的 `56.5 ms/step` 与 `bs=4` 的 `81 ms/step` 都可由
  `40 × (GPU 单层 + CPU MoE)` 解释；把 CPU GEMM 压到 0 也只能到 ~38 ms（`bs=4`），
  仍达不到 `26.7 ms`。达标路径只有 MTP（每步 2–3 token）或 routed MoE 全 GPU 化。

## 5. 对路线图的修订建议

| 优先级 | 事项 | 依据 |
|---|---|---|
| P0（唯一可达标路径） | DSPARK 3 层 MTP：先补 `tc_piecewise_forward_context` 注入，使 target-verify 图捕获可跑；再解决 `T=6` 的 CPU MoE 与 KV 预算 | `DECODE_DSPARK_MUSA_FINDINGS.md` |
| P2（辅助） | 用 FP8 释放的 10.7 GiB 换 `HotExpertPool` `S≥48`，把部分层从 CPU 移到 GPU，缩短串行链 | §2、§3 实测 |
| 放弃 | FP8 decode GEMV（纯 Triton 路线）、`xiaotu_moe` 变体调换 | §2、§3 实测 |

复现脚本：`probe/fp8_gemv_bench.py`、`probe/fp8_gemv_v2.py`、`probe/moe_variant_bench.py`
（均在 `GPU2`，`MUSA_VISIBLE_DEVICES=2`，GPU0 全程未触碰）。

## 6. DSPARK 验收率实测（决定 P0 上限的关键数据）

为避免影响生产实例，DSPARK 在**独立实例**上跑：`GPU2`、端口 `31011`、
`--mem-fraction-static 0.35`、`--cuda-graph-backend-decode=disabled`（eager，绕开图捕获阻塞）、
其余与 `dec13` 相同（`tools/run_dec15.sh`）。`health=200`，精度正常
（`' Paris. The population is 2.1 million. The Eiffel Tower'`）。

单请求 16 token（greedy）的 `meta_info`：

| 指标 | 实测 |
|---|---:|
| `spec_accept_length` | **2.29 token / verify** |
| `spec_accept_rate` | 0.229 |
| `spec_num_proposed_drafts` / `correct_drafts` | 35 / 8 |
| `spec_verify_ct` | 7 次 / 16 token |

**推论（把实测带进预算）**：MTP 的收益是「每步产出 ~2.3 token」，不是 5 token。
若图捕获打通且步时维持 `dec10` 的 `bs=4` 水平（81 ms/步，verify 窗口 T≈6 只会更贵），
单流上限约 `2.29 × 1000 / 81–100 ms ≈ 23–34 tok/s`；对照目标 `≥50 tok/s` 仍差 1.5–2×。
同时 `0.28` 显存分数下 KV 从 `3,153,664` 掉到 `164,352` token，违反 `4×512K` 约束。

⇒ **P0 即便完全打通，其上限也低于目标的 70%**；要接近 `50/150 tok/s` 必须把 routed MoE
搬上 GPU（`bs=1` 需把每层 1.8 ms 压到 0.5 ms 级），这是结构性改造而非本轮可完成的范围。
