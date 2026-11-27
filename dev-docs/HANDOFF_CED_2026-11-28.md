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
