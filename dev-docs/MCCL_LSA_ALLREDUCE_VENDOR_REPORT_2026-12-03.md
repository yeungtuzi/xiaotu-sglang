# MTT S5000（MUSA 5.2.0 / MCCL 2.30.4）基于 LSA Device API 的高频小中包 All-Reduce 实现、性能对比与原厂优化建议

> **文档说明**：本文档面向摩尔线程（Moore Threads）MCCL / MUSA 驱动与编译器研发团队，整理我们在 MTT S5000 上针对大模型 Decode 阶段高频小中包 BF16 All-Reduce 的自研 LSA（Load/Store Accessible）实现方案、与 `MCCL 2.30.4` 的定量性能对比、正确性验证记录，以及开发与压测过程中定位到的底层工程现象与改进建议。

---

## 核心结论摘要（Executive Summary）

在 MTT S5000（`mp_31`，MTLink 全互联 `MT2`）+ `MUSA 5.2.0` + `MCCL 2.30.4` 环境下，大语言模型推理（`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，48 层，`hidden_size=2560` BF16，单 token `5,120 B`）在每个 Decode Step 中需要于 MUSA Graph 内连续执行 **98 次 All-Reduce**。在此类高频小中包负载下，`MCCL 2.30.4` 在 4 卡上存在 `40.48–53.53 µs/AR` 的固定通信延迟平台（单步 98×AR 合计 `3.97–5.25 ms`），导致低并发场景下 TP=4 吞吐甚至低于 TP=2。

为此，我们基于 MCCL Device API（对称内存窗口 `mcclCommWindowRegister(..., MCCL_WIN_COLL_SYMMETRIC)` + 每 CTA 跨卡栅栏 `mcclLsaBarrierSession`）实现了轻量级 GPU 端 **1-shot Push-Write BF16 All-Reduce** 动态库（`libqfnmx_lsa_ar.so`，核心内核约百余行设备代码），并与 `MCCL 2.30.4` 组成互补路由（`<= 240 KB` 走 LSA，`> 240 KB` 或未按 256B 对齐自动回退 MCCL）：

- **4-GPU（GPU 0–3）Graph-98 微基准**：`5,120 B–245,760 B`（1–48 tok）单次延迟从 `40.48–53.53 µs` 降至 **`12.18–37.18 µs`**（加速 **`1.21×–3.63×`**），单步 98×AR 通信耗时从 `3.97–5.25 ms` 降至 **`1.19–3.64 ms`**。
- **2-GPU（GPU 0–1）Graph-98 微基准**：`5,120 B–245,760 B` 单次延迟从 `24.14–70.52 µs` 降至 **`8.96–24.07 µs`**（加速 **`1.68×–2.93×`**）。
- **端到端 LLM 推理（SGLang TP=4）**：
  - 单流 Non-MTP `4096+128` 吞吐由纯 MCCL 的 `33.48 tok/s` 提升至 `38.46 tok/s`（**`+14.9%`**，扭转 TP=4 慢于 TP=2 基线 `35.81 tok/s` 的通信倒挂）。
  - 结合 Adaptive MTP 与 `<= 240 KB` 宽窗口 LSA 后，`4096+128` 达 **`62.95 tok/s`**（相对 TP=4 Non-MTP 提升 `+63.7%`，相对 TP=2 Adaptive MTP `52.80 tok/s` 提升 `+19.2%`）；`16384+16` 达 **`67.93 tok/s`**（相对 TP=4 Non-MTP `36.30 tok/s` 提升 **`+87.1%`**）；并发 `bs=1..256` 最高Decode 吞吐达 **`1,253.3 tok/s`**。
- **原厂建议**：我们在实现与长稳压测中定位了 **5 项具备可复现证据的 MCCL / MUSA 底层现象与优化方向**（包括机内小包 LSA/LL 协议缺口、`musa/std/__atomic` 中 `thread_scope_system` fence 下沉语义、2-shot 多轮跨卡 barrier 开销、`MCCL_GRAPH_MIXING_SUPPORT=1` 图捕获异常、per-CTA barrier 下的 256B cacheline 伪共享规范），详见第 5 节。

---

## 一、背景与软硬件测试环境

### 1.1 硬件与互联拓扑

| 项目 | 配置与实测结果 |
| :--- | :--- |
| GPU 型号与架构 | Moore Threads `MTT S5000`（`PH100`，`--offload-arch=mp_31`，单机 8×80 GiB HBM） |
| 实测卡组 | 4 卡实验使用 `GPU 0–3`（均属 NUMA 0，CPU Affinity `0-63,128-191`）；2 卡实验使用 `GPU 0–1` |
| 卡间互联拓扑 | 经 `mthreads-gmi topo -m` 实测，GPU 0–7 两两之间均为 **`MT2`**（MTLink 全互联） |

`mthreads-gmi topo -m` 截取（GPU 0–3 全互连链路为 `MT2`）：

```text
        GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7  CPU Affinity   NUMA Affinity
GPU0     X    MT2   MT2   MT2   MT2   MT2   MT2   MT2   0-63,128-191   0
GPU1    MT2    X    MT2   MT2   MT2   MT2   MT2   MT2   0-63,128-191   0
GPU2    MT2   MT2    X    MT2   MT2   MT2   MT2   MT2   0-63,128-191   0
GPU3    MT2   MT2   MT2    X    MT2   MT2   MT2   MT2   0-63,128-191   0
```

### 1.2 软件栈版本

| 组件 | 实测版本与标识 |
| :--- | :--- |
| GPU 驱动 | `5.2.0-server`（`mthreads-gmi:2.4.2`） |
| 编译器（`mcc`） | `mcc version 5.2.0`（`clang version 14.0.0`, `git@sh-code.mthreads.com:sw/mtcc.git 8a8cb2971e3084fc442baeacb7447e3d73263dc8`） |
| MUSA Runtime | `MUSART_VERSION = 50200`（`musa_runtime_api.h`） |
| 集合通信库（`MCCL`） | **`MCCL 2.30.4`**（`MCCL_MAJOR=2`, `MCCL_MINOR=30`, `MCCL_PATCH=4`, `MCCL_VERSION_CODE=23004`） |

### 1.3 业务负载特征

- **推理框架**：SGLang（`sgl-musa-0516`）+ MUSA Graph
- **代表模型**：`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（权重 117 GB，48 层，Tensor Parallel `TP=4`）
- **张量形态**：`hidden_size = 2560`，数据类型 `BF16`（单 token 张量字节数为 `2560 × 2 B = 5,120 B`）
- **通信特征**：单次 Decode Step 在 MUSA Graph 内连续调用 **98 次 All-Reduce**。在 TP=4、低/中并发（`bs = 1..48`，即传输尺寸 `5 KB..240 KB`）下，98 次集合通信的固定启动与跨卡同步延迟成为主导瓶颈。

---

## 二、自研 LSA All-Reduce 实现方案（`libqfnmx_lsa_ar.so`）

### 2.1 编译方式与接入点

独立内核源码文件 `qfnmx_lsa_ar.mu`（13,641 字节）通过以下标准命令编译为共享库，并由 SGLang 分布式层（`python/sglang/srt/distributed/parallel_state.py`）通过 `ctypes` 直接调用：

```bash
/opt/musa52/musa/bin/mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  -I/opt/musa52/musa/include -I/opt/musa52/include \
  -L/opt/musa52/lib -L/opt/musa52/musa/lib \
  /h/musa52_so/src/qfnmx_lsa_ar.mu -lmccl -lmusart \
  -o /h/musa52_so/libqfnmx_lsa_ar.so
```

### 2.2 对称内存初始化与无锁双缓冲（Graph Capture/Replay 安全）

初始化函数 `qfnmx_lsa_init(rank, nranks, uid_bytes)` 执行流程如下：

1. 调用 `mcclCommInitRank` 建立独立通信域，并通过 `mcclCommQueryProperties` 校验 `props.deviceApiSupport && props.nLsaTeams >= 1`。
2. 调用 `mcclMemAlloc` 分配全局对称缓冲区并清零，通过 `mcclCommWindowRegister(comm, win_buf, win_bytes, &win, MCCL_WIN_COLL_SYMMETRIC)` 注册为对称窗口。
3. 申请设备端步数数组 `d_step`（长度 `GRID_A + GRID_B + grid_c`）与双缓冲槽位 `NUM_SLOTS = 2`：每个 CTA 进入核函数时仅在 `tid == 0` 读取本 CTA 的设备端步数 `s_prev = d_step[bid]` 并广播至共享内存，推算 `slot = s_prev & 1u`，在核函数末尾由 `tid == 0` 写回 `d_step[bid] = s_prev + 1u`。
   - **Graph 安全性**：由于槽位轮转与 Barrier ID 切换完全由设备端 `d_step[bid]` 驱动，Kernel 入参在每次捕获后完全静态，**无需 Host 端维护或传入 step 计数，天然支持 MUSA Graph 捕获及无限次重放**。
4. 通过 `mcclDevCommCreate(comm, &reqs, &devComm)` 申请 `reqs.lsaBarrierCount = 2 * (2 + 8 + grid_c)`（默认 `grid_c = 64` 时共 `148` 个 Barrier）。
5. **极低显存占用**：对称窗口总大小仅 `NUM_SLOTS * nranks * (STRIDE_A + STRIDE_B + STRIDE_C)`，即 `2 * nranks * 323,584 B` —— **4 卡仅占用 `2,588,672 B`（约 2.47 MiB），2 卡仅占用 `1,294,336 B`（约 1.23 MiB）**。

### 2.3 三阶段 1-shot Push-Write 内核设计

核心模板内核 `qfnmx_lsa_push_bf16_impl<ExplicitSysFence>` 固定以每 CTA 256 线程启动，按以下 3 个阶段在单次 Kernel Launch 内完成全规约：

1. **Phase 1 — Posted Push（远程对称写）**：
   每个线程以 `uint4`（`16 B = 8 × BF16`）向量化读取本地输入 `in_vec[i]`，并通过 `mcclSymPtr<uint4>(win, my_off).lsaPtr(r)` 直接向所有对端 rank（`r != me`）在当前 `slot` 下的对应偏移执行点对点写入（**跳过 `r == me` 本地自拷贝**，减少本地写带宽浪费）。若有非 8 元素对齐的标量尾（`tail_start = n_vec << 3`），统一交由最后一个 CTA（`bid == nblocks - 1`）逐元素推送。
2. **Phase 2 — Per-CTA 跨卡栅栏同步**：
   - 当模板参数 `ExplicitSysFence == true`（Regime C 宽网格路径）时，先执行一次显式 `__threadfence_system()` 确保远程 posted store 离开本地写出缓冲（详见第 5.2 节发现）。
   - 计算当前 CTA 专属的隔离 Barrier 编号：`bar_id = bar_base + slot * nblocks + bid`。
   - 调用 `mcclLsaBarrierSession<mcclCoopCta> bar(mcclCoopCta(), devComm, mcclTeamTagLsa(), bar_id); bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);` 完成仅限该 CTA 切片的跨卡同步。
3. **Phase 3 — 本地 HBM 规约与 FP32 累加写回**：
   所有 peer 的输入此时均已落盘至本卡 HBM。本卡直接从原始本地 `in_vec[i]`（免去自身经过窗口中转的写+读）以及其余 `nranks - 1` 个 peer 的本地接收窗口 `mcclSymPtr<uint4>(win, r_off).localPtr()` 读出数据，转换为 **FP32**（`__bfloat162float`）精确累加后再转回 `BF16`（`__float2bfloat16_rn`）写回 `out_vec[i]`（天然支持 `in == out` 原地规约），随后更新 `d_step[bid] = s_prev + 1u`。

### 2.4 三档完全隔离 Regime（A / B / C）与 MCCL 回退路由

由于混合并发下多个 MUSA Graph（如不同 batch size、MTP 验证步与普通 Decode 步）会交替重放，为防止不同 Grid 规模交替执行导致同一组 Barrier 或对称窗口槽位产生竞态，我们按消息字节数划分为 **3 档在窗口偏移、Barrier ID 区间与 `d_step` 切片上完全正交隔离的 Regime**：

| 档位 | 消息字节范围（含 BF16 Token 数） | 启动规模（Grid × Block） | 对称窗口单 Rank 单槽步长（Stride） | 分配 Barrier ID 区间 | 内核变体 / `ExplicitSysFence` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Regime A** | `<= 10,240 B`（1–2 tok） | `2 × 256` | `STRIDE_A = 12,288 B` | `0..3` | `qfnmx_lsa_push_bf16_kernel` (`false`) |
| **Regime B** | `10,241..65,536 B`（3–12 tok） | `8 × 256` | `STRIDE_B = 65,536 B` | `4..19` | `qfnmx_lsa_push_bf16_kernel` (`false`) |
| **Regime C** | `65,537..245,760 B`（13–48 tok） | `64 × 256`（`QFNMX_LSA_GRID_C` 可调，上限 64） | `STRIDE_C = 245,760 B` | `20..147` | `qfnmx_lsa_push_fenced_bf16_kernel` (`true`) |
| **自动回退** | `> 245,760 B` 或 `(in_ptr \| out_ptr) & 255 != 0` | — | — | — | 返回 `-2`，SGLang 无缝切回 **`MCCL 2.30.4`** |

**为何在 `> 245,760 B` 切回 MCCL 2.30.4**：1-shot Push-Write 的点对点写流量随卡数呈 `O(nranks)` 线性放大。实测表明在 4 卡 `>= 320 KB`（64–256 tok）区间，1-shot（`56–110 µs`）已不再优于 MCCL 的 Ring/Tree 集合调度（`46–86 µs`），因此通过 `-2` 返回码将大包自动交还给 `MCCL 2.30.4` 处理，实现全尺寸分段最优。

### 2.5 关键正确性保障：256B Cacheline 不交叠切片与指针守卫

在使用 per-CTA barrier 时，相邻 CTA 之间**没有全局栅栏同步**。早期若仅按 `uint4`（16 B）或按元素均分切片，在张量元素数非对称切分（例如长度 `L` 满足 `L % 4 != 0` 时导致每个 CTA 处理 `80 * L` 字节）会跨越同一条 256B L2 cacheline 边界，导致相邻 CTA 的无序读写与写回产生伪共享（false sharing）损坏数据。

最终方案采取三重硬约束彻底消除该隐患：
1. **入口 256B 对齐检查**：`if (((in_ptr | out_ptr) & 255u) != 0) return -2;`，保证输入与输出基地址按 256B 对齐。
2. **256B（16 × `uint4`）粒度的 CTA 切片划分**：
   ```cpp
   constexpr int ALIGN_VEC = 16;  // 16 * 16B = 256B cacheline-disjoint CTA slices
   const int n_vec = n_elems >> 3;
   const int n_chunks = n_vec / ALIGN_VEC;
   const int vec_begin = ((n_chunks * bid) / nblocks) * ALIGN_VEC;
   const int vec_end = (bid + 1 == nblocks)
                           ? n_vec
                           : (((n_chunks * (bid + 1)) / nblocks) * ALIGN_VEC);
   ```
   除最后一个 CTA 外，每个 CTA 的读写区间严格锁定在互不交叠的 256B 倍数区间。
3. **标量尾独占**：非 8 个 BF16 整除的尾部元素（`tail_start = n_vec << 3` 至 `n_elems`）全部并入末 CTA（`bid == nblocks - 1`）的同一区间尾部处理，与其余 CTA 共享的 cacheline 完全物理隔离。

---

## 三、与 MCCL 2.30.4 的性能对比

以下微基准均在 **MUSA Graph 内连续执行 98 次相同尺寸 All-Reduce（Graph-98）** 条件下测得，延迟取多进程（各 Rank）中的最大值，贴合 SGLang Decode 单步真实执行形态。

### 3.1 Graph-98 微基准对比（4-GPU：MTT S5000 GPU 0–3）

| 消息大小（等效 Token 数） | 当前所属 Regime | MCCL 2.30.4 (`µs/AR`) | 自研 LSA (`µs/AR`) | 加速比 | 98×AR 单步总耗时对比 (`ms`) | LSA 有效算法带宽 (`GB/s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `5,120 B`（1 tok） | Regime A (`G=2`) | `44.24` | **`12.18`** | **`3.63×`** | `4.34 -> 1.19` | `0.42` |
| `20,480 B`（4 tok） | Regime B (`G=8`) | `45.43` | **`14.29`** | **`3.18×`** | `4.45 -> 1.40` | `1.43` |
| `40,960 B`（8 tok） | Regime B (`G=8`) | `47.07` | **`20.99`** | **`2.24×`** | `4.61 -> 2.06` | `1.95` |
| `61,440 B`（12 tok） | Regime B (`G=8`) | `48.35` | **`21.43`** | **`2.26×`** | `4.74 -> 2.10` | `2.87` |
| `81,920 B`（16 tok） | Regime C (`G=64`) | `40.48` | **`30.08`** | **`1.35×`** | `3.97 -> 2.95` | `2.72` |
| `122,880 B`（24 tok） | Regime C (`G=64`) | `53.53` | **`32.92`** | **`1.63×`** | `5.25 -> 3.23` | `3.73` |
| `163,840 B`（32 tok） | Regime C (`G=64`) | `43.30` | **`35.80`** | **`1.21×`** | `4.24 -> 3.51` | `4.58` |
| `245,760 B`（48 tok） | Regime C (`G=64`) | `45.97` | **`37.18`** | **`1.24×`** | `4.51 -> 3.64` | `6.61` |

> **大包与 2-shot 对比补充（4-GPU `>= 327,680 B`，64–256 tok）**：
> - `MCCL 2.30.4` 在 `64 / 128 / 192 / 256 tok`（`320 KB – 1.25 MB`）下的实测延迟为 **`46.01 / 75.41 / 80.12 / 85.63 µs/AR`**；
> - 若强行扩展 1-shot Push-Write 至该区间，延迟升至 `56–110 µs/AR`；
> - 若改用基于两轮 `mcclLsaBarrierSession` 的 2-shot Reduce-Scatter + All-Gather 核，4 卡延迟高达 `121–226 µs/AR`（慢于 MCCL 2.30.4 约 `2.4×–3×`）。因此工程边界精准定在 `245,760 B`（48 tok），超出即由 MCCL 接管。

### 3.2 Graph-98 微基准对比（2-GPU：MTT S5000 GPU 0–1）

| 消息大小（等效 Token 数） | 当前所属 Regime | MCCL 2.30.4 (`µs/AR`) | 自研 LSA (`µs/AR`) | 加速比 | LSA 有效算法带宽 (`GB/s`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `5,120 B`（1 tok） | Regime A (`G=2`) | `24.14` | **`8.96`** | **`2.69×`** | `0.57` |
| `20,480 B`（4 tok） | Regime B (`G=8`) | `25.66` | **`11.47`** | **`2.24×`** | `1.79` |
| `40,960 B`（8 tok） | Regime B (`G=8`) | `27.68` | **`14.26`** | **`1.94×`** | `2.87` |
| `61,440 B`（12 tok） | Regime B (`G=8`) | `29.90` | **`15.15`** | **`1.97×`** | `4.06` |
| `81,920 B`（16 tok） | Regime C (`G=64`) | `35.68` | **`21.26`** | **`1.68×`** | `3.85` |
| `122,880 B`（24 tok） | Regime C (`G=64`) | `43.51` | **`21.30`** | **`2.04×`** | `5.77` |
| `163,840 B`（32 tok） | Regime C (`G=64`) | `51.00` | **`21.74`** | **`2.35×`** | `7.54` |
| `245,760 B`（48 tok） | Regime C (`G=64`) | `70.52` | **`24.07`** | **`2.93×`** | `10.21` |

值得关注的现象是：在 2-GPU 场景下，`MCCL 2.30.4` 在 `61 KB -> 240 KB` 期间延迟几乎随尺寸线性攀升至 `70.52 µs/AR`，而自研 1-shot LSA 仅从 `15.15 µs` 缓增至 `24.07 µs`，在 `240 KB` 处拉开了高达 **`2.93×`** 的延迟差距。

### 3.3 端到端 LLM 推理性能收益（SGLang TP=4，Qwen3.8-Flash-Next-MXFP4）

#### A. 单流（`bs=1`）输出吞吐对比

| 方案组合 | `4096+128` 吞吐 (`tok/s`) | `16384+16` 吞吐 (`tok/s`) | 说明 |
| :--- | :---: | :---: | :--- |
| TP=2 基线（Non-MTP，供多卡扩展参考） | `35.81` | — | 2 卡通信开销较小 |
| TP=4 Non-MTP + **纯 MCCL 2.30.4**（`LSA=0`） | `33.48` | `36.30` | 98×AR 通信延迟抵消算力切分收益，TP=4 反慢于 TP=2 |
| TP=4 Non-MTP + **LSA (`<= 64 KB`)** | `38.46`（**`+14.9%`**） | — | 消除 1–12 tok 通信瓶颈，恢复 TP=4 正向加速 |
| TP=2 Adaptive MTP（对照参考） | `52.80` | — | 2 卡 MTP 基线 |
| TP=4 **Adaptive MTP + 宽窗口 LSA (`<= 240 KB`)** | **`62.95`** | **`67.93`** | 相对 TP=4 Non-MTP 提升 `+63.7%` / **`+87.1%`**，相对 TP=2 MTP `+19.2%` |

#### B. 多并发 Batch Size Sweep（`bench_bs.py`，`n=512, new=128, base=64` 纯 Decode `tok/s`）

| 并发 `bs` | TP=4 Non-MTP（纯 `MCCL 2.30.4`） | TP=4 Non-MTP（`LSA <= 64 KB`） | TP=4 Adaptive MTP + `LSA <= 240 KB` |
| :---: | :---: | :---: | :---: |
| `1` | `36.3` | `43.0` | **`57.4`** |
| `8` | `170.9` | `181.3` | **`205.0`** |
| `16` | `228.1`* | `192.7` | **`270.6`** |
| `32` | `310.1` | `340.7` | **`453.7`** |
| `48` | — | `480.3` | `444.2` |
| `64` | `529.7` | `501.2` | `472.1` |
| `128` | — | `883.7` | `820.5` |
| `192` | — | `965.5` | **`1,034.6`** |
| `256` | — | `1,166.0` | **`1,253.3`** |

> 注：纯 `MCCL 2.30.4`（`LSA=0`）组仅采集了 `bs=1/8/16/32/64`（标 `*` 为早期同配置测得历史基线）。在高并发大 batch 区间（`> 48 tok`），LSA 主动返回 `-2` 回退至 `MCCL 2.30.4`，因此整体系统具备 **低/中并发低延迟 + 高并发高带宽** 的全区间收益。

---

## 四、正确性与长稳验证记录

所有验证均在修复 Regime C 显式系统级 fence 与 256B cacheline 不交叠切片后全量重新执行通过：

| 验证维度 | 测试工具与覆盖范围 | 验证规模 | 实测结果 |
| :--- | :--- | :--- | :--- |
| **98 连发非对齐与标量尾压测** | `test_lsa_burst_unaligned.py`（15 种尺寸，含 `66,560..240,640 B` 跨 Regime C 边界与 `66,564 B` / `87,046 B` 标量尾） | 12 轮 × 98 AR × 4 ranks = **70,560 次** | `total_fails = 0`, `max_abs = 0.000e+00` |
| **200 轮多尺寸回归压测** | `stress_lsa_200.py`（17 种尺寸覆盖三档 Regime 及回退边界） | 17 × 200 次 × 4 ranks = **13,600 次** | `total_fails = 0`, `max_abs = 0.000e+00` |
| **全模式功能与图捕获测试** | `test_qfn_lsa_2shot_mp.py --mode all`（Eager 原地/异地、MUSA Graph 混合尺寸、98/99 连续步、Multi-Graph 交替重放） | **4-GPU 34 项 + 2-GPU 34 项** | **全部 PASS**，`max_abs = 0.000e+00` |
| **端到端确定性与精度校验** | SGLang TP=4 在线服务：19 档输入长度（`L=12..127`）× 10 轮重复、`PPL(512)` 压测前后对比、`ruler --len 51 60` | 全量端到端请求 + `bs=1..256` 并发长稳 | 19 档均 `C1 = 0.000e+00`（`0/9` 差异）；`PPL(512) = 2.047598`（压测前后一致）；`ruler` 指标 `C1=0, C2=0, C3_50=4.957e-5, C3_59=1.367e-3`；全日志 **0 次 runtime fallback**、**0 异常** |

---

## 五、给原厂 MCCL / MUSA 团队的工程观察与优化建议

我们在基于 `MUSA 5.2.0` 与 `MCCL 2.30.4` 开发上述算子的过程中，通过微基准与源码级定位发现了以下 5 项现象与工程线索，谨供原厂 MCCL、MUSA Runtime 与编译器团队评估优化：

### 建议 1：建议在 MCCL 内置单机低延迟小中包（`<= 256 KB`）LSA / LL All-Reduce 路径（优先级：高）

- **实测依据**：在 MTLink 全互联（`MT2`）4 卡上，`MCCL 2.30.4` 对 `5 KB–240 KB` 消息存在 `40.48–53.53 µs/AR` 的固定开销平台；2 卡上在 `64 KB–240 KB` 更随消息长度升至 `29.90–70.52 µs/AR`。而业务侧仅依靠 1 个约 110 行设备代码的 1-shot Push-Write 核即可将该区间稳定压低至 `12.18–37.18 µs/AR`（4 卡，提升 `1.21×–3.63×`）和 `8.96–24.07 µs/AR`（2 卡，提升 `1.68×–2.93×`）。
- **建议**：对于需要连续执行数十至上百次 All-Reduce 的大模型推理（SGLang / vLLM），小中包（`<= 256 KB`）延迟直接决定单流 TPOT 与多卡扩展效率。建议 MCCL 在检测到单机全互联对称域且已启用对称窗口 / 图执行上下文时，原生启用类似的 **1-shot LSA Push 或 Low-Latency（LL/LL128）协议路径**，让上层框架开箱即用。

### 建议 2：建议核查 MUSA 5.2.0 `musa/std/__atomic` 中 `__thread_scope_system_tag` 的 release fence 下沉指令（源码级缺陷线索）

- **现象定位**：在调试 Regime C（`Grid=64 × 256`，`> 64 KB`）时，如果直接像 Regime A/B 那样仅调用：
  ```cpp
  bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);
  ```
  在 98 连发和端到端 LLM 压测下偶现对端 posted store 数据未完整可见的问题；而在 `bar.sync(...)` 之前显式插入 `__threadfence_system()` 后，经 70,560 次 burst 压测与 19 档确定性测试全部恢复 `0` 错误。
- **头文件线索**（`musa/include/musa/std/__atomic/functions/cuda_ptx_generated.h`，`MUSART_VERSION=50200`）：
  第 118–144 行中，`__atomic_thread_fence_cuda(int __memorder, __thread_scope_system_tag)`（132–144 行）与 `__thread_scope_device_tag`（118–130 行）调用了完全相同的内建函数（上方 72–74 行含 `.sys` 语义的模板处于注释状态）：
  ```cpp
  // 第 118-144 行节选：
  static inline __device__ void __atomic_thread_fence_cuda(int __memorder, __thread_scope_device_tag) {
    switch (__memorder) {
      case __ATOMIC_CONSUME:
      case __ATOMIC_ACQUIRE: __musa_fence_acq(); break;
      case __ATOMIC_SEQ_CST:
      case __ATOMIC_ACQ_REL: __musa_fence_acq_rel(); break;
      case __ATOMIC_RELEASE: __musa_fence_rel(); break;
      ...
    }
  }

  static inline __device__ void __atomic_thread_fence_cuda(int __memorder, __thread_scope_system_tag) {
    switch (__memorder) {
      case __ATOMIC_CONSUME:
      case __ATOMIC_ACQUIRE: __musa_fence_acq(); break;
      case __ATOMIC_RELEASE: __musa_fence_rel(); break;
      case __ATOMIC_SEQ_CST:
      case __ATOMIC_ACQ_REL: __musa_fence_acq_rel(); break;
      ...
    }
  }
  ```
- **建议**：请编译器与 Runtime / MCCL 团队确认在 `mp_31` 上 `__musa_fence_rel()` / `__musa_fence_acq_rel()` 是否覆盖跨卡 MTLink posted store 的 L2 全局排出语义，以及 `thread_scope_system` 下是否应映射为与 `__threadfence_system()` 等价的 system-scope fence；同时建议 `mcclLsaBarrierSession::sync` 内部自包含完整的 system-scope release 保证。

### 建议 3：建议评估降低多 CTA 跨卡 Device Barrier 开销，以支持 2-shot（RS+AG）中大包扩展

- **实测依据**：为了把 LSA 的低延迟收益进一步延伸到 `256 KB–2 MB` 区间，我们同步实现了基于两轮 `mcclLsaBarrierSession`（第 1 轮完成 Reduce-Scatter 写入同步，第 2 轮完成 All-Gather 广播同步）的 2-shot 内核。然而 4 卡上单次延迟达到 `121–226 µs/AR`，反而慢于 `MCCL 2.30.4`（`46–86 µs/AR`）约 `2.4×–3×`。
- **建议**：多 CTA 并发下高频跨卡原子屏障的同步成本目前限制了多阶段 Device API 集合算法的可行性，建议后续评估硬件辅助轻量级组同步/跨卡栅栏原语或低竞争 barrier 布局。

### 建议 4：排查 `MCCL_GRAPH_MIXING_SUPPORT=1` 在 MUSA Graph 捕获阶段的崩溃问题

- **实测依据**：在 SGLang 多进程 TP=4 环境下，当环境变量配置为 `MCCL_GRAPH_MIXING_SUPPORT=1` 时，MUSA Graph 捕获阶段执行到 `ncclAllGather` 会直接报错退出：`RuntimeError: NCCL error: unhandled musa error`；将 `MCCL_GRAPH_MIXING_SUPPORT` 设为 `0` 后图捕获正常通过。
- **建议**：由于 LLM 推理存在多 Graph 并发/与 Eager 混合调度诉求，建议 MCCL 团队排查 `MCCL_GRAPH_MIXING_SUPPORT=1` 在图捕获路径中的状态机或显存/流依赖处理缺陷。

### 建议 5：在 MCCL Device API 官方文档中明确「Per-CTA Barrier 下的 256B Cacheline 对齐规范」

- **实测依据**：当使用 `mcclLsaBarrierSession<mcclCoopCta>` 仅做单 CTA 内跨卡同步时，同卡相邻 CTA 之间不存在任何同步关系。我们在早期按 `80` 字节或任意向量倍数切分时，在非 4 整除长度（`L % 4 != 0`）下会跨 256B Cacheline 产生与相邻 CTA 之间的 L2 写回干扰，导致 98 连发测试出现非确定性误差（微基准 `max_abs = 2.25`，SGLang 端到端确定性 `C1` 报错率 `1/5–5/5`）。强制收紧为 **256B 指针检查 + `16 × uint4`（256B）不交叠 CTA 切片 + 标量尾归属末 CTA** 后彻底根除。
- **建议**：在 MCCL Device API 使用文档与官方示例代码中将该对齐前提列为明确规范，帮助生态开发者避免此类隐蔽的并发缓存一致性问题。

---

## 六、附：核心核函数骨架与调度逻辑参考

以下精简片段展示了自研方案的核心设备端同步、256B 切片与双缓冲机制（完整代码仅单 `.mu` 文件）：

```cpp
// 三档隔离参数（Regime A: G=2, Regime B: G=8, Regime C: G=64 & ExplicitSysFence=true）
template <bool ExplicitSysFence>
__device__ __forceinline__ void qfnmx_lsa_push_bf16_impl(
    const __mt_bfloat16* __restrict__ in, __mt_bfloat16* __restrict__ out, int n_elems,
    mcclDevComm devComm, mcclWindow_t win, size_t win_base_off, size_t stride_bytes,
    uint32_t bar_base, uint32_t* __restrict__ d_step) {
    __shared__ uint32_t s_prev;
    const int tid = threadIdx.x, nthreads = blockDim.x, bid = blockIdx.x, nblocks = gridDim.x;
    if (tid == 0) s_prev = d_step[bid];
    __syncthreads();

    const uint32_t slot = s_prev & 1u;
    const int me = devComm.lsaRank, nranks = devComm.lsaSize;

    // 256B cacheline-disjoint CTA 切片（16 * uint4 = 256B）
    constexpr int ALIGN_VEC = 16;
    const int n_vec = n_elems >> 3;
    const int n_chunks = n_vec / ALIGN_VEC;
    const int vec_begin = ((n_chunks * bid) / nblocks) * ALIGN_VEC;
    const int vec_end = (bid + 1 == nblocks) ? n_vec : (((n_chunks * (bid + 1)) / nblocks) * ALIGN_VEC);

    // Phase 1: Posted Push 至其他 peer 的对称窗口（跳过 r == me；标量尾由 bid == nblocks - 1 独占）
    const uint4* in_vec = reinterpret_cast<const uint4*>(in);
    const size_t my_off = win_base_off + ((size_t)slot * nranks + me) * stride_bytes;
    for (int i = vec_begin + tid; i < vec_end; i += nthreads) {
        uint4 v = in_vec[i];
        for (int r = 0; r < nranks; ++r) {
            if (r == me) continue;
            mcclSymPtr<uint4>(win, my_off).lsaPtr(r)[i] = v;
        }
    }
    // ... 末尾 CTA (bid == nblocks - 1) 推送 [n_vec << 3, n_elems) 标量尾 ...

    // Phase 2: 宽网格下显式系统级 fence + 每 CTA 隔离栅栏同步
    if constexpr (ExplicitSysFence) __threadfence_system();
    const uint32_t bar_id = bar_base + slot * (uint32_t)nblocks + (uint32_t)bid;
    mcclLsaBarrierSession<mcclCoopCta> bar(mcclCoopCta(), devComm, mcclTeamTagLsa(), bar_id);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    // Phase 3: 读本地 in_vec + peers 的 localPtr()，FP32 累加写回 out_vec（支持原地）
    uint4* out_vec = reinterpret_cast<uint4*>(out);
    for (int i = vec_begin + tid; i < vec_end; i += nthreads) {
        float acc[8];
        // ... 累加本地 in_vec[i] 与各 peer localPtr()[i]，__float2bfloat16_rn 写回 out_vec[i] ...
    }
    if (tid == 0) d_step[bid] = s_prev + 1u;
}
```

- **可调参数**：环境变量 `QFNMX_LSA_GRID_C` 支持调节 Regime C 启动 Grid 大小（范围 `1..64`，默认 `64`）。
- **边界防护**：入口校验 `if (((in_ptr | out_ptr) & 255u) != 0) return -2;` 与 `if (n_bytes > 245760) return -2;`，不满足条件即刻无损耗交还 `MCCL 2.30.4` 执行。
