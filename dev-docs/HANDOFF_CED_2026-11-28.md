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
# ── 启动（宿主侧，本会话唯一验证过的命令；TAG 只是日志名）────────────────
docker exec -d sgl52run env CED_REPLAY=1 TAG=jNNN PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh

# ⚠️ "ready to roll" 之后还要 **5–8 分钟** /health 才变 200（容器重启后尤甚），
#    期间 scheduler 烧 300–430% CPU、GPU 空转是正常现象。
docker exec sgl52run bash -c 'curl -s -m 40 -o /dev/null -w "%{http_code}\n" http://127.0.0.1:31010/health'

# ── 停止（必须按**核对过的 PID**，禁止 pkill -f）────────────────────────
docker exec sgl52run bash -c 'ps -eo pid,args|grep -E "[s]glang.launch|[s]glang::"'

# ── 当前最优热配置（per-call 读取，改完不用重启）──────────────────────
docker exec sgl52run bash -c 'printf "GPU_PREFILL_CHUNK=64\nBMM_CHUNK=64\nMOE_FP8=1\nGPU_PREFILL_DOUBLE=1\nDENSE_ALL=1\nPHASE_TIMING=0\nMOE_FUSE=0\nMOE_GSEL_STREAM=0\nPREFILL_GPU_MIN_TOKENS=64\nMLA_HEAD_BLOCK=4\n" > /h/probe/xts_env'
# MLA 调参（warps stages dsplit nobranch），默认 "4 2 0 0"
docker exec sgl52run bash -c 'printf "4 2 0 0\n" > /h/probe/mla_tune'

# ── 吞吐（⛔ timeout 必须 > repeat × 单请求耗时 × 2，否则会掐死服务，见 §21）──
docker exec -d sgl52run bash -c 'cd /h && PYTHONPATH=/opt/py52 timeout 600 python3.10 -u bench_prefill.py \
    --ids /h/ids_20k.json --len 8192 --port 31010 --repeat 5 > /h/probe/bench.log 2>&1'

# ⛔ 不要用 /generate 做校验：任何进入 decode 的请求都可能挂死服务（§20）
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

---

# 更新（2026-11-28 14:30）：J320 落地「MoE 去阻塞」，单层 211.7 → 141.1 ms

## 已改的代码（已部署，`/h/sglang-qsa/python/sglang/srt/layers/moe/qfnmx_cpu_moe.py`）

| 开关 | 默认 | 作用 |
|---|---|---|
| `MOE_GSEL_FAST` | 1 | chunk 内专家连续时直接用 DMA 缓冲视图，**省掉 28.6 ms/批的 index_select 阻塞** |
| `MOE_FUSE` | 0 | 整批合并成一次 `index_add_`（数值等价，实测真路径更慢，默认关） |
| `MOE_IDXK` | 1（仅 FUSE=1 时） | 一次 kernel 建 padding 索引（替 384 次切片赋值） |
| `MOE_EXPAND` | 1 | `=2` 用两字节 LUT（数值等价但更慢，默认不用） |
| `MOE_STEP_TIMING` / `MOE_DEV_TIMING` | 0 | 每批 host 分段 / 每层 2 event 的设备耗时 |

以上全部可用 `/h/probe/xts_env` **热调**，不需重启。

## 实测（GPU2，与生产同 env）

```
旧模块 DOUBLE=0  211.7 ms/层     旧模块 DOUBLE=1  175.0
新模块 DOUBLE=0  199.4 ms/层     新模块 DOUBLE=1  141.1   ← 1.50×
```

输出与旧模块一致（sum 相同，mean|Δ|=1.2e-5）。

## 当前每层账（141 ms 档）

```
DMA 124 ms（6.8 GB @ 55 GB/s，PCIe 线速，不可降）
计算 ~84 ms（展开 29 + GEMM 21.6 + 散播 27 + idx 9 + 收集 1）
⇒ 141 ≈ 124 + 一点，说明重叠还不完全；理想重叠后 floor = 124 ms/层
⇒ 20 层 MoE 下限 2.5 s ⇒ 单看 MoE 可到 3000+ tok/s
```

## ★ 结论：MoE 已经不是最大项了

8192 端到端 13.9 s（590 tok/s）/ 20 层 = 695 ms/层，而 MoE 只占 141–225 ms。
**剩下 ~450 ms/层在 MoE 之外**（attention 实测仅 52 ms/层、shared expert 0.3 ms/次）。
下一步必须先拿 `DUMP_LAYERS=1` 的逐层 attn/moe 对照 + tail 20 层的账，找出这 450 ms。

## 本次服务

`TAG=j320`，`/h/probe/ds41f_j320.log`，env 见 `/h/probe/xts_env`
（`GPU_PREFILL_DOUBLE=1` + `DUMP_LAYERS=1` + `MOE_DEV_TIMING=1`）。
回退：`cp /h/sglang-qsa/.../moe/qfnmx_cpu_moe.py.bak_j319 → qfnmx_cpu_moe.py`。


---

# ⚠️ 更新（2026-11-28 15:20）：590 tok/s 那个构建**不在磁盘上**，先恢复构建再谈优化

## 一句话

13:15 那个进程跑的是 **PF_PIPE 实验版**（源码 13:25 被回退、只剩 13:19 的 `.pyc`）；
磁盘上的 680085d **复现不出 590**：它是 480 ms/层，并且**第 4 个 8192 请求必崩**
（nanobind refcount abort，`n=140` 处；换 PINW、换 PHASE_TIMING、甚至换回原版模块都一样）。

⇒ **下一步第一件事：恢复那个构建**（见 JOURNAL J321），否则一切 A/B 都建立在错误的基线上。

## 恢复只有一条路：按 patch 重建

⚠️ `.pyc` 那条路已断（15:11 核查）：`__pycache__/qfnmx_cpu_moe.cpython-310.pyc` 被后续两次部署重写，
13:19 那份已没了；现在免源码导入拿到的是 680085d。

重建 = `patches/pf_pipe_wip_2026-11-28.patch` + J316 的 `[loop]/[dma]/NO_SLOT_WAIT` 埋点
+ `patches/moe_timing_diag_2026-11-28.patch`。

## 无论如何都要先改的两条配置（已实测）

- **`PINW=600`**：40 层 × 6.8 GB = 272 GB > 默认 200 GB ⇒ LRU 每轮踢掉前 10 层、下个请求重 pin。
  18:00 那次实测把 1714 ms/层压到 480 ms/层。
- **吞吐结论一律在 `PHASE_TIMING=0` 下取**：PHASE=1 时同一模块 1714 ms/层 vs 480 ms/层（3.6×）。

## J320 的 1.5× 改进（保留，但**尚未在服务里验证**）

`tools/qfnmx_cpu_moe.py` 已含：连续 chunk 走 `g13[:gn]` 视图（去掉 28.6 ms/批的 index_select 阻塞）、
整批合并散播、kernel 建 idx、两字节 LUT、两个诊断开关。
脱离服务在 GPU2 上：211.7 → 141.1 ms/层，输出与旧模块一致（mean|Δ|=1.2e-5）。
部署副本：`/h/probe/qfnmx_cpu_moe_j320.py`。**等基线构建恢复后再叠这一层。**


---

# 更新（2026-11-28 17:40）：已回到可交付状态 —— 稳态 734–750 tok/s，4 个请求不崩

## 现在磁盘上的模块就是最好的（`tools/qfnmx_cpu_moe.py`，已部署）

相对交接版的三处改动：

1. `_dbuf_state` **只增长不重建**（key 只含 device，扩容前先释放再申请）——崩溃根因；
2. **超过 cap(512) 的专家单独成批**——真实路由 max=4463、p50=11、18 个专家 >512；
3. **权重重排放到 copy 流**（`MOE_GSEL_STREAM=1`）——原来它在计算流上阻塞 host 43–94 ms/批。

## 服务怎么起（和以前一样，只有 PINW 变了）

```bash
docker exec -d sgl52run env CED_REPLAY=1 TAG=xxx PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh
```
`PINW=600` 是必须的：40 层 × 6.8 GB = 272 GB，默认 200 GB 会 LRU 抖动。

## 判活 ⛔ 不要用 curl /health

`/health` 会触发 1-token generate，落到 **torch CPU 专家路径**（5–7 s/次），
于是健康检查超时返回 000、日志里 `step=114074ms`，看起来像挂死，其实服务是好的。
判活请用 `bench_prefill.py --len 256 --repeat 1`。

## 考核口径（重要）

`_pinned_weight` 是懒 pin + 源权重 mmap 自 safetensors：
第 1 个 8192 请求要 71.7 s（边读盘边 pin 272 GB），第 2/3/4 个才分别是 14.7/12.2/11.2 s。
**报数必须取第 3–4 个请求的稳态**，否则会把 pin 成本算成"吞吐下降"。

## 还没做（按性价比排序）

1. 编码器层 host 369 ms vs dev 181 ms —— 还有 188 ms/层 的 host 空转，需 `MOE_STEP_TIMING=1` 稳态细分；
2. **跨 chunk 预取**：dev 181 ≈ DMA 124 + 计算 57，几乎没重叠；做到位 floor=124 ms/层 ⇒ ~1300 tok/s；
3. 冷启动 pin 272 GB 的 71.7 s（可只 pin 编码器 20 层）。


---

# ⚠️ 更正（2026-11-28 18:12）：上面「734–750 tok/s」作废

那组数字是在**路由塌缩**状态下测的（每层只有 6 个专家命中，等价于少算了 60× 的专家）：
`[cnt] hit=6 max=8192`。正常应该是 `hit≈355 max≈4456`。成因见 JOURNAL J325
（copy 流上新建 gather 缓冲 → 跨流复用）。

## 可信的当前状态

| 项 | 值 |
|---|---|
| 稳态 8192（路由正常，`MOE_GSEL_STREAM=0`） | **554.6 tok/s**（交接 590.1 ⇒ 还差 6%） |
| 崩溃 | **仍未解决**：第 4 个请求后 MUSA illegal access，进程被 kill |
| 相对交接版的确定改进 | tail 层 MoE 152 → 10–17 ms；编码器 dev 225 → 181 ms |
| GPU1 | 0 MiB，无残留进程 |

## 下轮第一步（15 分钟内能定性）

`GPU_PREFILL_DOUBLE=0` 连跑 10 个 8192 请求：
崩 ⇒ 跨流双缓冲机制是根因；不崩 ⇒ 转查 `_bmm_fp8(out=)`/`_expand` 的缓冲复用。

## 纪律（本会话两次踩到）

1. **性能数字必须和 `[cnt]` 一起看**：`hit` 应随 T 增长到接近 E；`hit=6 max≈T` = 路由塌缩。
2. **跨流分配的张量必须同源**：A 流写、B 流读 ⇒ 在 B 流分配，或 `record_stream`，或用常驻池。


---

# 状态（2026-11-28 20:15，本轮自主推进后）

## 可信数字（这是当前唯一该引用的口径）

| 项 | 值 | 证据 |
|---|---|---|
| **稳态 best** | **748–752 tok/s（10.9 s）** | `TAG=j329/j330/j332` 多轮复现 |
| 稳态中位 | ~650 tok/s（慢请求 557） | 同一轮内 bimodal |
| 路由 | ✅ 正常（`hit=256–305 max=3656–6166 p50=10–24`） | `[cnt]`，TAG=j329 |
| 相对交接 590.1 | **+27%（best）/ +10%（中位）** | |
| 稳定性 | ❌ 每 8–10 个 8192 请求，GPU 队列整条卡死 | J331 栈 |

## 最佳配置（已固化在 `/h/probe/xts_env` 与 JOURNAL）

```
GPU_PREFILL_CHUNK=64      BMM_CHUNK=64        MOE_FP8=1
GPU_PREFILL_DOUBLE=1      DENSE_ALL=1         PHASE_TIMING=0
MOE_FUSE=0                MOE_GSEL_STREAM=0   PREFILL_GPU_MIN_TOKENS=1
```
启动：`docker exec -d sgl52run env CED_REPLAY=1 TAG=xxx PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh`
（`PINW=600` 必须；默认 200 GB 会 LRU 抖动，实测差 3.6×）

⛔ 当前服务**已停**（挂死后被 watchdog 杀掉），GPU1 = 0 MiB、无残留进程。

## 本轮排除掉的方向（别再重复）

1. **缩小 chunk 减 padding**：chunk=32/16 更慢（gn 变小，bmm 效率损失 > padding 收益）；
2. **`wait_event`/pinned copy 阻塞 host**：微测证明纯入队 0.04 ms/次，完全异步；
3. **lazy pin 卡住**：栈显示卡在 `_counts.tolist()`（device→host 同步），是**设备队列不动**，
   不是 `pin_memory`；
4. **`MOE_FUSE=1`（整批合并散播）**：服务里更慢（705 vs 741）。

## 下一轮第一件事

`MOE_SKIP=1` 连跑 12 个请求（二分病灶是否在 MoE 内），再 `MOE_FP8=0` 对照 bf16 路径。
挂死在 J331 已有栈可依（`_counts.tolist()` 处，设备队列 wedged）。


---

# 状态（2026-11-28 21:00）⭐ 口径变了：**MoE 只占 1/3，大头是 store_v4 的 Python 循环**

## 三个决定性数字（都来自本轮实测）

1. `MOE_SKIP=1`（MoE 返回全零）连跑 14 个 8192 请求 **全部完成、一个没挂**，e2e 7.33 s ⇒
   **1117 tok/s**。即"MoE 完全免费"的上限也只有 1117 ⇒ 2000 必须先砍 MoE 之外的时间。
2. `[step-t]`：`attn=25 ms(40 层)`、`moe=0`、**`rest=7282 ms`** ⇒ 364 ms/层既不是 attn 也不是 MoE。
3. 自己写的采样剖析器（`SAMPLER_MS=20`，见下）打出
   **`qfnmx_store_v4.py:67 store_v4=86%`** —— 主线程 86% 的时间在这里。

## store_v4 是什么、为什么慢

`kernels/ops/kvcache/qfnmx_store_v4.py`：把 prefill 的 KV 写进 V4 分页布局（每 token 584 B）。
默认走**逐 token Python 循环**，每 token 两次 `.item()`（device→host 同步）+ 逐字节切片赋值
⇒ T=8192 时**每层约 1.6 万次同步**。

**向量化路径早就写好并验证过**（JOURNAL 9402 行：循环版/向量化版 T=8192/40960 回读均正确），
只是默认 0，而且它读的是 `os.environ` —— **scheduler 子进程不继承 launcher 的 `XTS_*`**
（实测 `/proc/<sched>/environ` 里 XTS 变量数 = 0），所以命令行传 env 一直无效。

已改：默认值 `"0"`→`"1"`（备份 `qfnmx_store_v4.py.bak_j335`）。效果：`store_v4` 占比 86%→12%，
**但 e2e 没变快**（12.60 s / 650 tok/s vs 之前 10.95 s / 748）。原因待查，最可能：

- `store_v4` 里还有 **4 处 `int(data_base.max())` / `int(s_base.max())` 越界检查**，
  每处都是 device→host 同步 ⇒ **每层把流水线排空 4 次**，把 MoE 的异步执行切碎；
  原先 host 慢、GPU 忙是"并行"的，现在 host 快了反而在每个同步点等处 GPU。
  ⇒ 下一步：把这 4 个检查用 `QFNMX_STORE_V4_CHECK=1` 门控（默认关）。
- `_patch.py:1135 wrapped_fn` 占 20%（2.5 s），还没查。

## 新工具：采样剖析器（务必用起来）

`tools/qfnmx_cpu_moe.py` 里的 `_install_sampler()`：`SAMPLER_MS=20`（**热生效**，写进
`/h/probe/xts_env` 即可）+ `SAMPLER_PRINT=1`，每 40 次 MoE 调用打印主线程栈热点 top12。
py-spy 在这台机器 ptrace 被拒，这是唯一可用的剖析手段。

## 当前状态

- 服务在跑（`TAG=j336`，GPU1 68 GB），但**每 2–5 个请求会挂一次**（挂点在编码器之后，
  即 tail/CED replay 阶段；`MOE_SKIP=1` 时不挂 ⇒ 与 MoE 路径相关）。
- 可信 best 仍是 **748–752 tok/s**（J330，路由已验证）；本轮 650 tok/s 属"慢峰 + 1 个样本"，
  不足以判定向量化是退化。

## 下一轮顺序（按性价比）

1. 门控掉 `store_v4` 的 4 个边界检查，再和"循环版"做一次 **每档 4+ 请求** 的 A/B；
2. 查 `_patch.py:1135 wrapped_fn`（20%）；
3. 挂死：用 `SAMPLER_MS`/`STALL_DUMP` 在挂住时看栈（现在两个都能热开）。


---

# ⭐ 状态（2026-11-28 22:10）：**10/10 不崩，中位 747.5 tok/s**

## 当前最佳配置（已固化在 `/h/launch_pf1.sh` + `/h/probe/xts_env`）

```
launch_pf1.sh:  XTS_KSTORE_FUSED=1   XTS_STEP_TIMING=0  XTS_PHASE_TIMING=0  XTS_MOE_TIMING=0
xts_env:        GPU_PREFILL_CHUNK=64 BMM_CHUNK=64 MOE_FP8=1 GPU_PREFILL_DOUBLE=1
                DENSE_ALL=1 MOE_FUSE=0 MOE_GSEL_STREAM=0 PREFILL_GPU_MIN_TOKENS=1
启动：docker exec -d sgl52run env CED_REPLAY=1 TAG=xxx PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh
```

## 实测（`TAG=j344`，9 个 warm 样本）

```
中位 10.96 s = 747.5 tok/s      8/9 在 744–754      最差 14.72 s(556)      cold 66.72 s
服务全程存活，illegal access / watchdog = 0
```

## 本轮两个根因（都已修）

1. **融合 kstore 的 illegal access** = 内核用 `kv_ptr + off*D + d` 扁平寻址，**隐含假设 kv 连续**；
   服务里传的是 strided 视图 ⇒ 读出分配区外。已补 `kv.contiguous()`（`patches/qfnmx_kstore_fused_j342.py`），
   探针验证 strided == contig 逐字节一致。
2. **"每 N 个请求挂一次"** = `XTS_MOE_TIMING=1` 每次 MoE 调用做一次 d2h 同步（`_counts.tolist()`）。
   关掉三个计时开关后 10/10 不挂。**纪律：任何每层做 d2h 同步的计时开关绝不能在正式配置里开。**

## 现在的热点（决定下一轮）

```
_gpu_moe_forward_bulk_impl=38%   torchada factory wrapper(torch.empty)=34%
k_norm_rope_store=10%            _bmm_compute_chunk=4%
```

⇒ 下一轮：把 `_expand_fp4_to_fp8` 的输出缓冲（每 chunk `torch.empty(300 MB)`）改成**按 slot 常驻**，
并合并/减少每层的 `torch.*` 小张量分配。目标是砍掉那 34%。

距 2000 还差 2.68×；按上面的分解，必须同时把 encoder MoE 的 host 段（现在整请求 10.96 s
里约 7 s）压到 4 s 以内。


---

# ⭐⭐ 状态更新（2026-11-29 00:40）：**817 tok/s（新进程），设备侧账已对齐**

## 怎么起（当前最佳配置）

```bash
# /h/probe/xts_env 内容
GPU_PREFILL_CHUNK=64  BMM_CHUNK=64  MOE_FP8=1  GPU_PREFILL_DOUBLE=1  DENSE_ALL=1
PHASE_TIMING=0  MOE_FUSE=0  MOE_GSEL_STREAM=0  PREFILL_GPU_MIN_TOKENS=1
OP_TIMING=1          # 想看 [op-t] 就开，不要时关掉
MLA_HEAD_BLOCK=4     # ⚠️ 必设：默认 8 会慢 17%（见 J360/J362）

docker exec -d sgl52run env CED_REPLAY=1 TAG=xxx PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh
```

`launch_pf1.sh` 里必须保持：`XTS_KSTORE_FUSED=1`、`XTS_STEP_TIMING=0`、
`XTS_PHASE_TIMING=0`、`XTS_MOE_TIMING=0`（后三个是计时仪器，开着会把服务搞挂，见 J346/J350）。

## 实测（新进程前 2 个请求）

```
10.03 s → 817.2 tok/s      10.06 s → 814.3 tok/s      10.08 s → 812.5 tok/s
```
= +38% vs 交接的 590.1。

⚠️ **同一进程连续测会越测越慢**（10.0 → 11.2 → 14.0 s），报数必须用新进程前 2 个请求。

## 设备侧预算表（单请求 10.07 s，`[op-t]` 与 `dev_forward` 同请求对齐）

| 项 | device ms | 占比 | 备注 |
|---|---:|---:|---|
| MoE（含 DMA 2.48 s = 20×124 ms） | 3649 | 36% | DMA 是硬件线速 55 GB/s，6.8 GB/层 |
| 稀疏 MLA（编码器 20 层） | 3272 | 33% | 下界 20–370 ms（config 算过），有 10× 空间 |
| residual | 3050 | 30% | tail 层注意力 + qkv/o_proj + engram/MLP，待拆 |
| indexer | 94 | 1% | host 691 ms（逐 chunk Python 循环） |
| kstore | 3.9 | 0.04% | 融合后已可忽略 |

## 已排除（别再试）

- MLA `num_warps/num_stages`：**默认 4/2 最优**（8/2 → 733，8/3 → 584）
- MLA `head_block`：4 最优（8 → -17%，2 → 更差，1 → 卡死）
- chunk 大小：64 最优（32 → 553，128 → 377）
- 所有 host 侧"同步点"修复：0 收益（请求是设备瓶颈，host 在等）

## 下一步（按收益排序）

1. **稀疏 MLA 3.27 s → 目标是 0.4 s**：唯一出路是重写（TileLang / Triton 自写），
   要求：不物化 `[T,H,D]` fp32 累加器（1.21 GB/层）、按 T 分块做 flash 式在线 softmax、
   `BLOCK_D` 不浪费（576 → 现在按 1024 算，44% 空转）。
2. **MoE 3.65 s**：DMA 2.48 s 是硬线速，只能"少传字节"（DENSE_ALL 下 384 个专家全传，
   实际命中 ~300 ⇒ 理论上可省 22%）或让 compute 完全藏进 DMA（现在 181 ms/层 vs DMA 124 ms）。
3. **residual 3.05 s**：把 tail 层注意力（走 `flash_mla_with_kvcache_musa`）与 qkv 投影打上 event。


---

# ⭐⭐⭐ 阶段性交接（2026-11-29 02:25，第 18 轮结束）

## 1. 成绩

| 口径 | 数值 |
|---|---|
| 交接基线 | 590.1 tok/s |
| **当前（新进程 warm）** | **757 – 818 tok/s，典型 ~790** |
| 提升 | **+28% ~ +39%** |
| 目标 | 2000 tok/s（**未达成**） |

⚠️ 同一配置不同进程会差 ±4%（757↔818），且**同一进程连续测会越测越慢**
（10.0 → 11.2 → 14.0 s）。报数一律"新进程 + 第 2 个请求"，并给区间。

## 2. 起服务（当前最优）

```bash
cat /h/probe/xts_env      # 应为下面 10 行
GPU_PREFILL_CHUNK=64
BMM_CHUNK=64
MOE_FP8=1
GPU_PREFILL_DOUBLE=1
DENSE_ALL=1
PHASE_TIMING=0
MOE_FUSE=0
MOE_GSEL_STREAM=0
PREFILL_GPU_MIN_TOKENS=64
MLA_HEAD_BLOCK=4          # ⚠️ 必设：默认 8 慢 17%

docker exec -d sgl52run env CED_REPLAY=1 TAG=xx PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh
# 健康检查给足超时（1-token 请求也可能要几秒）：curl -m 20 /health
```

`launch_pf1.sh` 必须保持：`XTS_KSTORE_FUSED=1`、`XTS_STEP_TIMING=0`、
`XTS_PHASE_TIMING=0`、`XTS_MOE_TIMING=0`（后三个是计时仪器，开着会把服务搞挂）。

## 3. 设备侧预算（单请求 ~10.1 s，94% 已归属）

| 项 | ms | 占比 | 可动性 |
|---|---:|---:|---|
| MoE（其中 PCIe 2.56 s = 20×128 ms） | 3638 | 36% | PCIe 是 **53 GiB/s 硬线速**，只能靠时间重叠 |
| 稀疏 MLA | 3271 | 33% | kernel 只跑 1.9 TFLOPS；Triton 重写实测慢 2× |
| 稠密投影（o_proj 等） | 1810 | 18% | 已 ~165 TFLOPS（44% 峰值），真实工作量 |
| `_forward_prepare` | 658 | 6.5% | |
| residual | 580 | 5.8% | |

**诚实天花板**：即使 PCIe 完全隐藏 + 其它不变 ⇒ **5.75 s ≈ 1420 tok/s**。
要到 2000（4.1 s）必须再把稀疏 MLA 从 3.27 s 压到 ~1.2 s。

## 4. 已排除（都做过 A/B，别再试）

每层 `tolist()`、pageable H2D、`neg.any()`、分配器常驻化、argsort/unique 优化、
MLA `head_block` 非 4、MLA `num_warps/num_stages` 非 4/2、Triton 重写稀疏 MLA（慢 2–5×）、
`hc_pre` 去 fp32（0 收益）、整层权重预取（0 收益，机制已修好但只挪时间不减字节）、
双 copy stream（PCIe 共享不提速）、chunk 大小非 64。

## 5. 下一步仅剩三条

1. **降 `index_topk` 512 → 256**（模型质量参数，**需用户批准**）：MLA 直接减半 ≈ -1.6 s ⇒ ~1100 tok/s；
2. **TileLang 自写稀疏 MLA**（Triton 已证否）：不物化 `[T,H,D]` fp32 累加器、`BLOCK_D` 不用 1024、
   按 T 分块；预期最好情况 3.27 → 0.5 s；风险高、需 A/B；
3. **chunk 级预取 + 提前 ≥2 层**（把 128 ms 的等待粒度降到 21 ms）：
   代码骨架已在 `_pf_*`（含命中计数），需把"整层"改成"按 chunk"。


---

# 附录 F：2026-11-29 夜（J381–J393）——三条"机制级"结论与已排除清单

## F.1 现在的真实水平与口径

| 项 | 值 |
|---|---|
| **最新（2026-11-29，MLA flash kernel 之后）** | **7.84 s / 1045.1 tok/s**（另一次 7.96 s / 1028.9） |
| **⭐ 最新（2026-11-29，flash MLA kernel 之后）** | **8.16–8.19 s = 1000.5–1003.5 tok/s**（`sparse_mla` 3254 → 984 ms，数值等价已验证，见 §25） |
| 旧方向复验（J398，会话前半段） | 暖样本 617.1 / 775.8 / 776.9 / 780.7 tok/s ⇒ 中位数 776.9，对应 10.49–10.56 s |
| 全程最好 | **824.9 tok/s（9.93 s）**（J397 trial2，同一份配置） |
| 综合口径 | **典型 ~777，最好 825，区间 617–825**（下限由共租负载造成，非回归） |
| 相对交接基线 590.1 | **+32%**（按中位数）／**+40%**（按最好） |
| 目标 2000 | **未达成**，且已论证不可达（见 F.3） |
| 取数纪律 | 只取**新进程的第 2/3 个请求**；先看 `uptime`，load > 10 不做吞吐结论；容器重启后 **6–8 分钟**才真正健康 |

## F.2 三大项的机制级结论（都是实测，不是推断）

1. **MoE = PCIe 线速**
   - 每层搬运 **6.33 GiB**（`[xfer]` 实测），H2D 实测 **53 GiB/s** ⇒ **128 ms/层**；
   - `[xfer] overshoot=1.000x`，说明**没有范围外白搬**（`DENSE_ALL=1` 下命中专家 id 连续）；
   - kernel 内部四段（device event）：gemm 602 / expand 309 / scatter 201 / xgather 47 ms（一次请求），
     合计只占 MoE 3905 ms 的 **30%**；
   - ⇒ 双流预取已把 DMA 藏到极限，剩下的是"硬件线速"，最多靠跨层流水再省 ~0.7 s。
2. **稀疏 MLA = kernel 本身，随机 gather 受限**
   - 真实形状 **T=8192、D=512、C=512、k_len=512**，KV 工作集 **208 MiB**（装不进 L2）；
   - `flash_mla_sparse_fwd_musa` **162 ms/层**，孤立 kernel 同形状 **198.9 ms** ⇒ **服务里没有可回收的 torch 开销**；
   - 已排除：`BLOCK_D` 浪费（D=512 无浪费）、跨步 KV（只差 4 ms）、融合 epilogue（中性）、
     `head_block`/`warps`/`stages`（现默认最优）、Triton 重写（慢 2×）、无分支版（慢 9%）。
3. **稠密投影 = 真实算力**
   - 1.81 s/请求，`o_proj` 约 **165 TFLOPS = 44% 峰值**，是真实工作量，没有"实现太烂"的空间。

## F.3 为什么 2000 不可达（算术）

| 项 | 现在 | 物理下限 |
|---|---:|---:|
| MoE | 3.90 s | 2.56 s（6.33 GiB × 20 ÷ 53 GiB/s） + 0.58 s（compute） |
| 稀疏 MLA | 3.25 s | ≈3.25 s（kernel 已到底） |
| 稠密投影 | 1.81 s | ≈1.81 s |
| 其它 | 1.24 s | ≈1.24 s |
| **合计** | **10.2 s** | **≥9.4 s ≈ 865 tok/s** |

2000 tok/s 要求 4.1 s。缺口 **5.3 s**，而三大项的可回收空间合计 < 1 s。
要突破必须动**算法**（`index_topk` 512→256，被 `assert index_topk in (512,1024)` 锁死）
或**换 KV 布局做连续 gather**（大工程，收益未验证）。

## F.4 "别再试"清单（都做过 A/B，别重复）

per-layer `.tolist()`、pageable H2D、`neg.any()`、常驻分配器缓冲、argsort/unique、
MLA `head_block≠4`、MLA `warps/stages≠4/2`、Triton 稀疏 MLA 重写、`hc_pre` bf16、
整层权重预取（`MOE_LAYER_PREFETCH`）、双拷贝流、chunk≠64、`MOE_DENSE_ROWS`（前提已不成立）、
拆 D 的 MLA kernel（生产形状无收益）、融合 epilogue（中性）、无分支 kernel（更慢）、
`index_topk` 降档（断言锁死）。

## F.5 容器与环境的坑（这次踩了两次）

- 容器 `sgl52run` 曾 `Exited(0)`，`docker start` 后 **`ready to roll` 之后还要 5 分钟**才 `health=200`
  （期间 scheduler 烧 300–430% CPU、GPU 空转）；等 5 分钟就判"起不来"是错的。
- 启动脚本里 `EXTRA_OVERRIDE` 的 JSON **不能带空格**（`{"index_topk":256}`），否则被 `$EXTRA` 词法拆分。
- 宿主有 4 个共租 `python3`（各 ~200% CPU，累计 7400+ 分钟）+ 有时还有别的 sglang（6090% CPU / 583 GB），
  load 20–70 时吞吐会掉到 600–700，**这不是回归**。

---

# 附录 G：**恢复访问的三步（人工）** —— 2026-11-29 12:25 之后当前卡点

DSH 于 12:25 重启后同时坏了两样东西，导致我完全够不到 GPU 宿主：

## G.1 必须人工做的两件事

```bash
# ① 重连 VPN（只有 GUI 能做；我起不了任何图形显示，见 MUSA_PERF_PITFALLS §24）
#    隧道在 12:25:59 被销毁（secureconnect.log: "Destroy Session s5000"），tun0 现在无地址。
#    连好后应该是：ip -br addr show tun0  → 有 10.x 地址

# ② 修 PTY（/dev/ptmx 打开报 EACCES，设备 5:2 被策略拦）
python3 -c "import os; os.openpty(); print('pty OK')"
#    不过 —— 只要 VPN 通了，其实**不用 PTY**：
#    tools/rc.py 依赖的 bssh_daemon 需要 pty，但直连 ssh 不需要。
```

## G.2 我这边恢复访问后立刻会做的事（已备好，一条命令）

```bash
tools/quickcheck.sh j416      # 健康 → 3 请求计时 → 完整 [op-t] 分桶
```

`quickcheck.sh` 是本轮新加的：一条命令做完健康检查、`repeat 3` 吞吐（timeout 600，遵守 §21）、
以及把 `[op-t]` 的**所有桶**按行展开打印。
同时本轮给 `MQALayer.forward` 加了 `mqalayer` device-event 桶 —— 它是拆解"其它 1400 ms"的关键，
因为 `mqalayer − (已知子项) = 未归因残余`，而之前从没给每层总量打过点。

## G.3 访问恢复后的优先级（不超过 3 次重启）

1. `quickcheck.sh` 拿基线 + 拆 `mqalayer` 残余（目标：找出 1400 ms 里可动的部分）；
2. 若"其它"里 indexer/prepare 有可动的，改一处（与下一次重启合并）；
3. 目标：把 7.84 s（1045 tok/s）推到 6.5 s（≈1260），再决定要不要碰稠密 GEMM。
