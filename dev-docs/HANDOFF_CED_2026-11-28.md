# 交接：ds41f prefill 提速（CED + fp8）— 2026-11-28

## 目标（唯一验收口径）

TP=1 单卡，真实服务端到端 **T=8192 prefill tok/s**，达标线 **2000 tok/s**。
口径铁律：ds41f 是 CED，prefill 只跑前 20 层 encoder；H2D 下限 138 GB（@55 GB/s ⇒ 2.5 s ⇒ 天花板 ≈3277 tok/s）。

## 当前实测

| 配置 | 8192 | 稳定性 |
|---|---|---|
| CED 关 + bf16 | 338–399 tok/s | 稳定 |
| **CED 关 + fp8** | **387 tok/s（+15%）** | **稳定（当前可交付）** |
| CED 开 + bf16, SPLIT_FAST=0 | 169.0 tok/s | 首请求后崩 |
| CED 开 + bf16, SPLIT_FAST=1 | 147.7 tok/s | 首请求后崩 |
| CED 开 + fp8 | 请求内崩 | 崩 |
| CED 开 + CPU tail | 37.3 tok/s | 已否决 |

## 已证实 / 已否决

**证实**
- CED 功能正确：tail 层只处理 128 行（`[moe-shape] L=37..39 T=128`）；
- 崩溃发生在**请求响应之后**（`ced_stability.sh`：R1 出数 → `after R1 health=000`）；
- backend 中**没有任何显式释放 tail 元数据**的代码（grep `late_layer_tail = None` / `close_late_layer` / `free_late` 全无命中）⇒ 靠 GC 析构，疑似析构时设备 kernel 仍在飞行；
- `SPLIT_FAST=0` 比 `=1` 更快（169.0 vs 147.7）。

**否决**（均已实证）
1. tail 行数 vs topk 行数错配（`T==ids` 一致）；
2. 分配器 use-after-free（`alloc` 恒定 57.07 GiB）；
3. `_order/_offs_l` 跨 T 复用越界（快慢路径都能跑完 R1）；
4. tail 层搬全专家（`DENSE_MIN_T=4096` 已门控，tail 走 hit-set）。

## 下一步（按顺序）

1. **修收尾崩溃**（首要）：在 `exit_late_layer_tail` 之后、`ForwardBatch` 释放前
   ```python
   torch.musa.synchronize()
   batch.late_layer_tail = None
   ```
   验证：`CED=1 + bf16 + SPLIT_FAST=0`，连发 3×8192，要求全程 `health=200`。
2. **压 tail 开销**：CED 下 encoder ≈25 s、tail 20 层 eager 开销 ≈30 s（~1.5 s/层）；
   用 `patches/musa_graph_arena.py` 的 `maybe_wrap_graph_ctx()` 包住 tail（固定 128 行），
   遵守 qfn 三铁律：`out=` 预分配、arena 切内存、**捕获区内零同步/零 print**。
3. **叠 fp8**（已验证 +15%），最后再测 8192 单数字。

## 运行手册

```bash
# 启动（宿主侧）
docker exec -d sgl52run env CED_REPLAY=1 bash /h/launch_pf1.sh
# 运行时热调参（per-call 读取，无需重启）
docker exec sgl52run bash -c 'printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\n" > /h/probe/xts_env'
# 稳定性/吞吐
docker exec -d sgl52run bash /h/ced_stability.sh
```

诊断开关：`MOE_DBG_SHAPE=1`（层号/形状）、`TAIL_TRACE=1`（tail 生命周期 + alloc）、`DUMP_LAYERS=1`。

## 关键陷阱（已踩过）

- `launch_pf1.sh` 的 `EXTRA_OVERRIDE` **会覆盖**默认参数且**必须 export**，否则 CED 标志静默丢失；
- 1024-token 崩溃与 CED 无关（CED 关也崩），别再用小 prompt 做 CED 诊断；
- 服务启动 ≈9–10 分钟，重启必须打包多组实验。

---

# 更新（2026-11-28 深夜）：CED 已跑通，最好 590 tok/s

## 当前最好配置（稳定，多次 health=200）

```
CED_REPLAY=1
GPU_PREFILL_CHUNK=64
MOE_FP8=1
BMM_CHUNK=64
MEMFRAC=0.50
BULK_PIPE=0
SPLIT_FAST=0
```
⇒ **8192 = 590.1 tok/s**（起点 399，1.48×）。

## 已解决

1. **CED 在 MUSA 能跑**：tail 层确认 `T=128`（`[moe-shape]`），20 层 encoder + 20 层 tail；
2. **崩溃根因 = MUSA OOM**（`Tried to allocate 2.23 GiB`，发生在 L=20 第一个 tail MoE）；
   修法：`T < SMALL_T_LOOP(256)` 时退回逐专家循环 + `chunk=16..64` + `MEMFRAC=0.50`；
3. **fp8 通路有效**（`MOE_FP8=1`，`bmm mode = out`），`bmm_n=64` 最佳。

## 逐层实测（`DUMP_LAYERS=1`）

```
L16..L19: attn=52 ms/层      ← attention 很便宜
L20..L27: attn=4–26 ms/层
total_wall(encoder) = 503 ms = attention 52 + 路由 MoE 226 + 其它 ≈225
```
天花板（无 MoE）：8192 = 7.35 s（1114.8 tok/s）。

## ★ 下一步最大机会（J307）

日志原文：`Config does not support fused shared expert(s). Shared experts fusion optimization is disabled.`
⇒ shared expert 走独立 dense 路径，≈**225 ms/层**（774 GFLOP ⇒ 3.4 TFLOPS，峰值 0.9%）。
**做法**：在我们的 `qfnmx_cpu_moe` 里把 shared expert 当作第 385 个必选专家并入分组，
与路由专家共用 fp8 bmm 快路径（若其权重是 fp8 则直接 `_quant_rows`+`_bmm_fp8`，跳过 LUT）。
预期 225 → 5–15 ms/层 ⇒ 省 ≈4.2 s ⇒ **~845 tok/s**。

## 之后

- DMA 跨层预取（124 ms/层藏进 attention）；
- attention 52 ms/层已不是瓶颈，暂不动。
