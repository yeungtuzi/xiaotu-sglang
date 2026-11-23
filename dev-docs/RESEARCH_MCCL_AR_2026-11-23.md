# 研究笔记：MCCL all-reduce 高延迟的根因（2026-11-23）

**结论先说**：链路协商为 **PCIe 5.0 x16（Current=5, 16x）⇒ 单向 64 GB/s**；
实测 P2P D2D 拷贝 **35.4 GB/s（55%）**、MCCL all-reduce 大消息 **21.8 GB/s**——都是 PCIe 级，**没有用上 MTLink**。
拓扑矩阵显示 GPU 两两 **MT2**（MTLink 2.0 在位），MCCL 日志也承认 `Detected all mtlink`，但同时报
`TOPO Detect Failed`。⇒ **AR 的 46 µs 不是应用软件问题，是驱动/MCCL 的拓扑识别与数据通路问题。**

> 更正：`mthreads-gmi -q` 里的 **1600 GBps 是 HBM 带宽规格（FB Memory Spec Bandwidth）**，不是链路带宽；
> 早期笔记把它当成链路带宽是错的。链路带宽请看 PCIe 段（Generation 5 / Width 16x）与 `mthreads-gmi topo` 的 MT2 标记。

---

## 1. 依据的来源

| 来源 | 内容 |
|---|---|
| [MCCL 环境变量文档](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/env/) | `MCCL_PROTO=LL/Simple`、`MCCL_ALGO=Ring`、`MCCL_P2P_LEVEL=LOC/MTL/NVB/...`、`MCCL_MTLS_ENABLE`（MTLink Sharp）、`MCCL_P2P_USE_MUSA_MEMCPY`、`MCCL_MAX_NCHANNELS/MAX_CTAS/NTHREADS` |
| [MCCL 最佳实践](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/troubleshooting/best_practice/) | 延迟高 → 查算法选择（`MCCL_ALGO`）；小数据用 `LL`、大数据用 `Simple`；`MCCL_TOPO_DUMP_FILE` 导出拓扑 |
| [用户缓冲区注册（MTLS）](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/usage/bufferreg.zh-CN/) | MTLink Sharp 零拷贝注册要求：`mcclMemAlloc` 分配 + 图内发起或 `mcclCommRegister`；**支持图捕获** |
| [摩尔线程 AI 工厂报道（2025-07-30）](https://www.eet-china.com/news/202507314372.html) | 官方口径：**ring all-reduce ≈ 53 µs；FC8（单机 8 卡全连接）≈ 7.8 µs**；MTLink 2.0 为 one-sided 共享内存模型，支持 load/store/atomic；ACE 异步通信引擎可做 reduce |
| [MUSA Driver API](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/core_api/driver_api_reference/) | peer access 需显式启用（`muCtxEnablePeerAccess` / `MU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS`） |
| [国产 GPU 卡间通信解析（二手，置信度低）](https://kaifayun.com/article/weixin_29190651/1090641) | MTLink 2.0 单机 8 卡全互联、每卡 7 接口、单链路双向 240 GB/s；无 MTLink 的机器用 MTLink Bridge |

---

## 2. 本机实测（worker32093，GPU1↔GPU2，TP=2）

| 项 | 实测 | 说明 |
|---|---:|---|
| `mthreads-gmi topo -m` GPU1↔GPU2 | **MT2** | MTLink 2.0 直连，全 8 卡两两 MT2 |
| PCIe 链路协商 | **Generation 5 / Width 16x** | ⇒ 单向理论 **64 GB/s** |
| `mthreads-gmi -q` FB Memory Spec | 1600 GBps | **HBM 带宽**（非链路） |
| `can_device_access_peer(0,1)` | **True** | peer 映射可用 |
| **P2P D2D 拷贝** 16 / 64 / 256 MB | **31.1 / 34.5 / 35.4 GB/s** | PCIe 5.0 x16 的 55%，但只有 **H2D 的 62%** ⇒ P2P 通路不是直连/不高效 |
| **H2D（host→dev）256 MB** | **57.4 GB/s** | **= 理论 64 GB/s 的 90%**，证明 PCIe 链路本身健康 |
| D2H 256 MB | 56.3 GB/s | 同上 |
| 本地 D2D 拷贝 256 MB（对照） | 670.8 GB/s | 排除 `copy_` 自身开销 |
| `/sys/.../current_link_speed` | **32.0 GT/s ×16** | 即 PCIe 5.0 x16 |
| MCCL all-reduce 5 KB | **46.4–48.5 µs** | 延迟主导 |
| MCCL all-reduce 16 MB | **21.8 GB/s** | 2 rank ring：每字节过链两次 ⇒ PCIe 5.0 上限约 32 GB/s，达成 **68%** |
| MCCL 关 P2P（走 SHM）16 MB | 19.6 GB/s | 与 P2P 相近 ⇒ P2P 未带来收益 |
| MCCL 日志 | `Detected all mtlink, use larger buffsize(20M)` | 识别到 MTLink |
| MCCL 日志 | `graph/topo.cc:819 MCCL WARN TOPO Detect Failed.` + `TOPO Detect Server Type :0` | **拓扑识别失败**，回落到保守配置 |
| MCCL 拓扑增强插件 | `No plugin found (libmccl-topo-enhance.so)` | 插件缺失 |
| MCCL 版本 | **2.1.5** | — |

### 2.1 环境变量全扫（5 KB all-reduce，均无改善）

| 配置 | 延迟 |
|---|---:|
| 基线（`MCCL_PROTOS=2`） | 48.5 µs |
| `MCCL_PROTO=LL` | 48.4 µs |
| `MCCL_PROTO=Simple` | 46.4 µs |
| `MCCL_PROTO=LL + MCCL_P2P_LEVEL=MTL` | 48.3 µs |
| `MCCL_MTLS_ENABLE=1` | 48.4 µs |
| `MCCL_MTLS_ENABLE=1 + PROTO=LL` | 52.8 µs |
| `MCCL_P2P_USE_MUSA_MEMCPY=1` | 46.1 µs |
| `MCCL_MAX_CTAS=8` / `NTHREADS=128` | 46.1–46.4 µs |

### 2.1b 关键对比：H2D 57.4 GB/s vs P2P 35.4 GB/s

同一条 PCIe 5.0 x16 上：

| 通路 | 带宽 | 占理论 64 GB/s |
|---|---:|---:|
| H2D（host→GPU） | **57.4 GB/s** | **90%** |
| D2H | 56.3 GB/s | 88% |
| **P2P（GPU1→GPU2）** | **35.4 GB/s** | **55%**（= H2D 的 **62%**）|
| MCCL ring all-reduce | 21.8 GB/s | 34%（= ring 上限 32 GB/s 的 68%）|

**H2D 能跑到 57 GB/s 说明链路没问题**；P2P 只有它的 62%，说明 GPU↔GPU 的搬运
既没走 MTLink（否则应远超 64 GB/s），在 PCIe 上也不是最优路径
（典型原因是 ACS/IOMMU 把 P2P 抬到 RC 甚至主机内存中转，文献也提到 MTLink Bridge 需要 ACS 支持才能开 P2P）。

### 2.2 带宽扫描（16 MB，均无改善）

`MCCL_MAX_NCHANNELS=16/32`、`MCCL_MAX_CTAS=32`、`MCCL_NTHREADS=512`、组合配置：全部 **21.7–22.0 GB/s**。

**⇒ 结论：这不是"没配对参数"，而是通路本身没走 MTLink。**

---

## 3. 与官方参考数字的差距

| 场景 | 官方数字 | 本机 | 差距 |
|---|---:|---:|---:|
| All-reduce 延迟（ring） | 53 µs（8 卡） | 46 µs（2 卡） | 同量级 ⇒ 我们跑的就是 ring |
| All-reduce 延迟（FC8/MTLink 全连接） | **7.8 µs** | 46 µs | **5.9×** |
| 若走 MTLink（官方称单链路 240 GB/s 双向） | ≥ 100 GB/s 量级 | 21.8 GB/s（MCCL） | **≥5×** |

---

## 4. 对工程的影响

* decode 每步 **147 次 AR**，单次 46 µs ⇒ 6.4 ms GPU 时间 + 同步开销 ≈ **24 ms/步**（单流 55.9 ms 的 43%）；
* 若 AR 能到官方 FC8 的 7.8 µs 量级，**单流 decode 17.89 → 26+ tok/s**（+45%）；
* 关掉 AR 的实测上限就是 **26.98 tok/s**，说明这条通路的收益上限已经量化。

---

## 5. 需厂家确认/修复（附证据）

1. **`TOPO Detect Failed`（topo.cc:819）** 与 `TOPO Detect Server Type :0`：为何 gmi 能识别 MT2，MCCL 的拓扑探测失败？
2. **P2P D2D 拷贝仅 31 GB/s**（PCIe 4.0 x16 峰值）：MTLink 直连的卡为何拷贝不走 MTLink？是否需要额外驱动/固件/内核模块开关？
3. **`libmccl-topo-enhance.so` 缺失**：该插件是否为本机 SKU 必需？从何处获取？
4. **MCCL 2.1.5** 是否有更新版本针对 MTLink 全连接（FC8）做了修正？
5. MTLS（MTLink Sharp）零拷贝注册：应用侧使用 `mcclMemAlloc + mcclCommRegister` 是否能绕过当前的低带宽通路？
6. 是否存在 `MCCL_*` 之外的**拓扑覆盖开关**（强制 FC8 / 强制 MTL 路径）？

---

## 6. 应用侧可尝试的两条自救路线（下一步）

### 6.1 用 MTLS 注册的自研 AR（不依赖 torch 的 buffer）
按文档：`mcclMemAlloc` 分配 + `mcclCommRegister`（或图内发起）⇒ 走 MTLink Sharp 零拷贝。
若该路径绕开当前 ring/P2P 实现，可能拿到 7.8 µs 量级。

### 6.2 用对称窗口 + load/store 自研 AR（NVSHMEM 式）
文档提到 `mcclWinGetUserPtr` / `mcclGetLsaDevicePointer`（对称窗口、LSA 可见地址），
且 MTLink 2.0 是 **one-sided 共享内存模型，支持 load/store/atomic**。
⇒ 通过对称窗口拿到 peer 的 LSA 地址后直接 load/store（或走 ACE 的 reduce），
可完全绕开 MCCL 的集合通信实现。

**注**：我们此前"kernel 写 peer 显存不落地"（J119）的结论**需要重新审视**：
当时用的是普通 `torch.empty` + 手工交换指针，既没有对称窗口，也没有确认 peer 映射方式；
在 MTLink 的 one-sided 模型下，正确的做法应是使用对称窗口/`mcclGetLsaDevicePointer`。

---

## 7. 复现脚本（本仓库）

| 脚本 | 用途 |
|---|---|
| `dev-docs/repro/mccl_lat.py` | 5 KB all-reduce 延迟 |
| `dev-docs/repro/mccl_size_sweep.py` | 延迟–带宽曲线（5 KB…16 MB） |
| `dev-docs/repro/mccl_sweep.py` | MCCL_* 环境变量扫描 |
| `dev-docs/repro/p2p_copy.py` | 裸 P2P D2D 拷贝带宽 |
| 拓扑/topo dump | `MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,ENV MCCL_TOPO_DUMP_FILE=...` |

---

## 8. 新增：单进程 vs 多进程 —— **AR 延迟差 3 倍**（2026-11-23 晚）

### 8.1 厂家自带基准 `all_reduce_perf`（无 Python 开销）

`/usr/local/musa-4.3.5/mccl_test/all_reduce_perf`，`mpirun -np 2`，GPU1/2：

| 消息大小 | 8 B | 5 KB | 64 KB | 1 MB | 16 MB |
|---|---:|---:|---:|---:|---:|
| 延迟 (µs) | 43.6 | 43.5 | 46.7 | 83.0 | 584.2 |
| 带宽 (GB/s) | — | 0.12 | 1.40 | 12.6 | 28.7 |

* 8 B 也要 **43.6 µs** ⇒ 纯协议/启动延迟，与消息大小无关；
* `MCCL_PROTO=LL` 42.8 µs、`-z 0`（非阻塞）42.8 µs、`-G 10`（图内发起）**129 µs（更差）** ⇒ **都不是解**；
* 我们自己 Python 测的 46 µs ≈ 43 µs（MCCL）+ 3 µs（torch 调度），说明 torch 侧没有多少可省。

### 8.2 单进程双卡：13–14 µs（**3.1×** 提升）

用 `mcclCommInitAll(comms, 2, {0,1})` 在**一个进程里驱动两张卡**
（脚本 `dev-docs/repro/mccl_win_lat.py`，ctypes 直接调 libmccl）：

```
数值验证 all-reduce(sum): dev0=1.0000 dev1=1.0000 （期望 1.0/1.0）   ← 结果正确
普通 torch 张量, 未注册                                 14.1 us/call
```

| 模式 | 5 KB all-reduce |
|---|---:|
| 2 进程（MPI / torchrun） | **41–46 µs** |
| **单进程双卡（mcclCommInitAll）** | **13.2–14.1 µs** |

⇒ **46 µs 里大部分是"跨进程"开销（IPC/握手），不是链路、不是消息大小、也不是 torch**。
同一块硬件、同一份 MCCL，单进程就能做到 14 µs（接近厂家 FC8 的 7.8 µs 量级）。

### 8.3 对称窗口（MTLS）注册：可用但需要 VMM 缓冲

* MCCL **2.11.4** 头文件里 **没有** `mcclCommRegister` / `mcclWinGetUserPtr` / `mcclGetLsaDevicePointer`，
  但有 **`mcclCommWindowRegister` / `mcclCommWindowDeregister`**（对称窗口）与 `mcclMemAlloc/mcclMemFree`；
* 对普通 `torch.empty` 指针调用 `mcclCommWindowRegister` 返回 `rc=1`（失败）——符合文档：
  MTLS 要求缓冲区来自 `mcclMemAlloc`/VMM（`MU_MEM_HANDLE_TYPE_FABRIC`）分配；
* `mcclMemAlloc` 调用成功 ⇒ 下一步可在 VMM 缓冲上完成注册并测量是否进一步低于 14 µs。

### 8.4 结论与下一步

1. **AR 的 46 µs 有 3 倍空间在"进程模型"上**，而不是在 MCCL 参数上；
2. 工程含义：若引擎以"单进程双卡"方式跑 TP=2，AR 从 24 ms/步 降到 ~7 ms/步
   ⇒ 单流 decode 17.89 → **~22 tok/s**；
3. 或者：用**自研 AR**（单进程双卡 + 我们自己的 kernel/握手）可能更低；
4. 待验证：VMM 缓冲 + `mcclCommWindowRegister` 能否低于 14 µs；
   以及 `mcclMemAlloc` 是否给两卡**相同的虚拟地址**（若是，自研 kernel 可直接 load/store peer）。

---

## 9. 版本现状与升级路径（2026-11-23 晚）

### 9.1 本机当前版本

| 组件 | 本机 | 说明 |
|---|---|---|
| OS / 内核 | Ubuntu 22.04.5 / 5.15.0-105-generic | 与官方推荐环境一致 |
| MT Linux Driver | **5.2.0-server** | 已是最新主版本线 |
| MTBios（GPU 固件） | **4.3.40** | 见 9.4 的已知问题（>4.3.43 需配套） |
| MUSA Toolkit | **4.3.5**（`/usr/local/musa-4.3.5`） | 落后 |
| MCCL | **2.1.5**（`release_musa_4.3.0_s5000`） | 落后，**缺 MTLS/LSA API** |
| mthreads-gmi | 2.4.2 | — |

### 9.2 官方已有更新（S5000 可下载清单）

来源：[developer.mthreads.com MUSA SDK（MTT S5000）](https://developer.mthreads.com/resources/musa-sdk?gpu=MTT+S5000&cpuArch=x86_64&os=Ubuntu&osVersion=22.04)

`4.3.6_CC3`、`4.3.7_CC3`、`4.3.8_CC3`、`5.1.0_CC3`、**`5.2.0_CC3`**（我们当前 ≈ 4.3.5）。
另有第三方汇总称 **MUSA 5.3.0 + MCCL 2.5.0** 已发布（置信度中，需以官方页面为准）。

### 9.3 **MUSA SDK 5.2.0 正是我们要的东西**（官方发布说明原文）

> **MCCL**：支持 MCCL Base Comm / CommProperties；**支持 MCCL DevComm / Window / LSA Pointer / Team-LSA，
> GPU 可直接读写其他 GPU 数据，通信可在 kernel 内部发起，降低 MoE 专家并行、投机解码等场景的通信延迟。**

配套组件版本：MT Linux Driver **5.2.0**、MUSA Toolkit **5.2.0**、muDNN 3.4.0、**MCCL 2.4.0**、
Triton-MUSA 3.6.0、**TileLang-MUSA 0.1.8**、MATE 0.2.3。

⇒ 我们分析得出的唯一出路（**kernel 内发起、直接读写 peer 显存、可进图**）在 5.2.0 里是**官方能力**；
我们的 4.3.5/MCCL 2.1.5 上自然做不到（也解释了 §8.3 的 `mcclCommWindowRegister` 失败与 J119 的"peer store 不落地"）。
顺带：**TileLang-MUSA 0.1.8** 也在 5.2.0 里，可一并解决我们之前 TileLang 受限的问题。

### 9.4 升级注意

* 驱动已是 5.2.0，与 SDK 5.2.0 的驱动要求一致；**无需换驱动**即可装 Toolkit 5.2.0；
* 已知问题（官方）：**MTBios > 4.3.43 时 EDC counter 变更需要 Driver 5.2.0 + dcgm 1.1.6 + mtml 2.4.2**；
  本机 MTBios 是 4.3.40，因此**暂不需要动固件**；
* 建议路径：先在一台同型号机器/容器里装 SDK 5.2.0 与 torch_musa 对应版本，验证
  ① 现有 sglang fork 能否直接跑；② MCCL 2.4.0 的 Window/LSA 是否把 AR 延迟降下来。

### 9.5 关于"MTLink 错误报告"——需要澄清

我此前**没有**说过 MTLink 链路上有大量错误报告；我报的是：

* `mthreads-gmi topo`：GPU 两两 **MT2**（链路正常、全连接）；
* MCCL 日志：**`TOPO Detect Failed`（graph/topo.cc:819）** 与缺 `libmccl-topo-enhance.so`（**拓扑探测**失败，不是链路错误）；
* 内核日志（`dmesg`）里 **没有** `mtgpu`/`mtlink` 的 err/timeout/reset 记录；
* `mthreads-gmi -q` 的 ECC/Retired Pages 均为 **N/A**（该 SKU 不上报这些计数器），也没有 Xid/Replay/CRC 类计数。

⇒ 目前**没有任何"链路错误"证据**；能确认的只有"MTLink 拓扑未被 MCCL 正确利用（数据面走 PCIe）"。
若需要链路级误码/重传计数，得靠厂家工具（MTDCGM / mtml）。

---

## 10. 实测：MUSA SDK 5.2.0 + MCCL 2.4.0 把 5 KB AR 从 42.0 µs 降到 **24.9 µs（−41%）**

### 10.1 并行安装（不动原环境）

SDK 包 `MUSA_SDK_5.2.0_CC3.1_DEB.zip`（4.60 GB）→ 装到
`/home/mccuseradmin/s5000/musa-5.2.0`（`/` 已满，只能用 `/home` 的 436 GB）：

* MCCL 2.4.0：`mccl/install.sh -i --prefix <prefix>`（lib+include）
* MUSA Toolkit 5.2.0：`musa_toolkits_5.2.0/install.sh -i -d <prefix>` → 实际落在 `<prefix>/musa`
  （**注意**：该脚本对含空格的路径会 `cp` 失败却仍打印 Successfully，需先把 `MUSA Toolkits_5.2.0` 改名）

环境：`LD_LIBRARY_PATH=<prefix>/lib:<prefix>/musa/lib`、`PATH=<prefix>/musa/bin:$PATH`
（**不能**只把 MCCL 2.4.0 塞进 torch 的 LD_LIBRARY_PATH：torch_musa 2.9.0 是为 4.3.5 编的，会加载失败）。

### 10.2 基准（`dev-docs/repro/mccl_bench_thr.c`，单进程双卡 + 每卡一线程，避开 `musaSetDevice` 抖动）

| 消息 | MCCL **2.1.5**（MUSA 4.3.5） | MCCL **2.4.0**（MUSA 5.2.0） | 变化 |
|---|---:|---:|---:|
| **5 KB** | 42.0 µs | **24.9 µs** | **−41%** |
| 64 KB | 46.9 µs | 31.4 µs | −33% |
| 1 MB | 82.9 µs | 71.1 µs | −14% |
| 16 MB | 583.9 µs（28.7 GB/s） | 565.3 µs（29.7 GB/s） | −3% |

* 2.1.5 的 42 µs 与厂家 `all_reduce_perf` 的 43.6 µs 吻合，说明测量口径可信；
* 2.4.0 的收益集中在**小消息延迟**（正是 decode 场景），带宽基本不变 ⇒ 印证"AR 是延迟问题"；
* 之前记的"单进程 13.2 µs"是 torch + 未切换设备的测量假象，**不可比**，以本表为准。

**工程换算**：decode 每步 147 次 AR ⇒ 24 ms → **约 14.3 ms**；单流 17.89 → **约 21 tok/s（+18%）**。

### 10.3 5.2.0 带来了我们一直缺的 API

`mccl.h`（2.4.0）里已有：

| API | 用途 |
|---|---|
| `mcclCommRegister` / `mcclCommDeregister` | 本地 MTLS 零拷贝注册 |
| `mcclCommWindowRegister` / mcclWindow/`mcclWinGetUserPtr` | 对称窗口 |
| **`mcclGetLsaDevicePointer`** | **取对称窗口在某个 LSA rank 上的设备地址 ⇒ 自研 kernel 可直接 load/store peer** |
| `mcclMemAlloc` | VMM 分配（MTLS 要求） |

⇒ 下一步可实现"**kernel 内发起 AR**"（LSA 直写 + ACE reduce），有望把 24.9 µs 再压一个量级。

### 10.4 复现

```bash
P=/home/mccuseradmin/s5000/musa-5.2.0
g++ -O2 -pthread -I$P/musa/include -I$P/include dev-docs/repro/mccl_bench_thr.c \
    -L$P/lib -L$P/musa/lib -lmccl -lmusart -o mccl_bench_thr
LD_LIBRARY_PATH=$P/lib:$P/musa/lib MUSA_VISIBLE_DEVICES=1,2 ./mccl_bench_thr
```

---

## 11. 存储现状：`/data` 快但只读，容器无法“挪过去”

| 挂载点 | 容量/可用 | 实测速度 | 容器内可写 |
|---|---|---|---|
| `/`（overlay，宿主 `/var/lib/docker`） | 246 GB / **0 可用（100%）** | — | 是（但空间已满） |
| `/home/mccuseradmin/s5000` | 631 GB / **436 GB 可用** | 写 **488 MB/s**、读 **825 MB/s**（direct I/O） | 是 |
| `/data/models` | 13 TB / 11 TB 可用 | 读 **2.8 GB/s**（NVMe，direct I/O） | **否（只读挂载）** |

* `/data` 在容器里是 **read-only**（`dd` 直接报 `Read-only file system`），所以**我们的东西挪不过去**；
* 容器本身也挪不了：镜像层/可写层在**宿主的 `/var/lib/docker`**（容器内即使 root 也看不到），
  要挪得在宿主上把 dockerd 的 `data-root` 指到 `/data/...` 并重启 docker（会影响这台机器上所有容器/其他 agent）；
* 我们已在 `/home` 落地的重物：SDK zip 4.6 GB + 解包 SDK ≈8 GB + MUSA 5.2.0 前缀 ≈12 GB（速度 0.5–0.8 GB/s，够用）。

**结论**：
1. 想让 `/` 真正降下来，只能宿主侧操作（`docker system df` → 清理镜像/日志/停止的容器），我们在容器内无能为力；
2. 若希望我们的构建产物放 `/data`，需要宿主把 `/data/...`（例如 `/data/work`）以 **rw** 挂进容器，或重挂 `/data/models` 为 rw；
3. 当前 `/home` 的 436 GB + 0.5–0.8 GB/s 对我们（SDK/权重/编译产物）已经够用。

---

## 12. 评估：厂家镜像 `training-suite:v2.2.0`（2026-11-20）里有我们要的吗？

已拉取（43.9 GB 解包，宿主机 `/` 现在 77 GB 可用）并逐项检查：

| 组件 | 镜像内 | 我们的需要 | 结论 |
|---|---|---|---|
| OS | Ubuntu 22.04.5 ✓ | 同宿主 | ✓ |
| MUSA Toolkit | **4.3.10**（`/usr/local/musa-4.3.10`，mcc 5.1.0） | 比我们 4.3.5 新 | 可参考 |
| **MCCL** | **2.1.10** | 需要 ≥2.4.0（LSA/Window/DevComm） | ❌ **太旧** |
| `mcclGetLsaDevicePointer` | **0 处** | kernel 内 AR 的必需 API | ❌ 没有 |
| sglang | **0.5.12.post2.dev14+musa.v2.2.0.rc5**（`/home/sglang/python`） | 我们是 0.5.16 自维护 fork | 可 diff |
| torch / torch_musa | 2.9.0.post1 | 我们 2.9.0 | 版本接近 |
| triton | 3.2.0+musa4.3.10 | 我们 3.2/3.6 | — |
| vllm | 0.10.1.2.dev0 | 不用 | — |
| mate | 0.2.8.post2 | 可选 | — |

**结论：它不是我们 AR 目标所需的那块拼图**——MCCL **2.1.10** 比我们已装的 **2.4.0** 还旧，
且**没有 LSA Pointer / Window / DevComm**，因此无法做"kernel 内发起 AR"。

它的价值在另外两处：
1. **MUSA 4.3.10 + torch_musa 2.9.0.post1**：比我们现役 4.3.5 新一代，可用来验证
   "换 4.3.10 是否比 4.3.5 快"（含 MCCL 2.1.10 vs 2.1.5 的延迟差）；
2. **厂家维护的 sglang 0.5.12-musa**：`distributed/parallel_state.py` 与
   `device_communicators/pynccl_wrapper.py` 里有 MCCL 适配痕迹，**值得和我们 fork 做 diff**，
   看厂家是否已有"减少 AR 次数/合并 AR"的现成做法。

---

## 13. 三代 MUSA 栈的 AR 实测对比（决定切哪一代）

同一份基准（`dev-docs/repro/mccl_bench_thr.c`，单进程双卡、每卡一线程、GPU1/2）：

| 栈 | 5 KB | 64 KB | 1 MB | 16 MB |
|---|---:|---:|---:|---:|
| MUSA **4.3.5** + MCCL 2.1.5（现役） | 42.0 µs | 46.9 | 82.9 | 583.9（28.7 GB/s） |
| MUSA **4.3.10** + MCCL 2.1.10（厂家 `training-suite:v2.2.0`） | 40.2 µs | 47.7 | 82.0 | 583.0（28.8 GB/s） |
| MUSA **5.2.0** + MCCL **2.4.0** | **24.9 µs** | **31.4** | **71.1** | 565.3（29.7 GB/s） |

**结论：**
1. 厂家 4.3.10 镜像对 AR **几乎无改善（−4%）**，不值得为 AR 切过去；
2. **只有 5.2.0 + MCCL 2.4.0 有实质收益（−41%）** ⇒ 决定切这一代；
3. 也顺带说明：厂家维护的 sglang 0.5.12-musa 里**没有**任何"减少/合并 AR"的技巧
   （`parallel_state.py` 里 MCCL 只出现在两处注释与一处 `"musa": "mccl"` 映射；
   `quick_all_reduce.py` 无 MUSA 支持）——这条借鉴路线**到此为止**。

## 14. 磁盘守卫（用户要求：`/` 可用 < 30% 就清我们的垃圾）

新增 `tools/disk_guard.sh`（宿主侧执行）：

* 触发条件：`df /` 可用 **< 30%**；
* 清理项（只动我们自己的）：
  1. `/var/lib/apport/coredump/*`（历史事故：我们的 python 崩溃产生过 121 GB）；
  2. 容器内 `/tmp/*.json.tmp`（triton autotune）与 `/tmp/tvm_kernels-*`（TVM/TileLang 缓存）；
  3. 悬空镜像与构建缓存（`docker image prune -f` / `builder prune -f`）；
  4. 我们自己的 `pull_*.log`；
  5. `--aggressive` 时可删厂家 `training-suite` 镜像（43.9 GB，评估已完成）。
* 已在 `tools/launch.sh` 里加 `ulimit -c 0`，从源头避免再产生几十 GB 的 core dump。

---

## 15. **更优解：MUSA 5.1.0 + MCCL 2.3.0（本机已有镜像，且自带 torch_musa 2.9.1）**

宿主机上已有的本地镜像 `local/musa-pytorch:s5000-sdk5.1-py310` 里：

| 组件 | 版本 |
|---|---|
| MUSA Toolkit | **5.1.0** |
| MCCL | **2.3.0**（无 LSA API） |
| torch / **torch_musa** | **2.9.1 / 2.9.1**（配套！） |

同一份 AR 基准：

| 栈 | 5 KB | 64 KB | 1 MB | 16 MB |
|---|---:|---:|---:|---:|
| 4.3.5 + MCCL 2.1.5 | 42.0 µs | 46.9 | 82.9 | 583.9 |
| 4.3.10 + MCCL 2.1.10 | 40.2 µs | 47.7 | 82.0 | 583.0 |
| **5.1.0 + MCCL 2.3.0** | **24.4 µs** | **30.2** | **70.0** | 562.9（29.8 GB/s） |
| 5.2.0 + MCCL 2.4.0 | 24.9 µs | 31.4 | 71.1 | 565.3 |

**结论：5.1 与 5.2 的 AR 性能相同（24.4 vs 24.9 µs），但 5.1 镜像自带配套的 torch_musa 2.9.1**
⇒ **落地首选 5.1.0，而不是 5.2.0**（后者缺 torch_musa，厂商 PyPI 对本机 403）。
LSA Pointer（kernel 内 AR）仍只有 5.2.0 才有，属于"下一阶段"能力。

**下一步**：在 `local/musa-pytorch:s5000-sdk5.1-py310` 里把我们 sglang fork 跑起来
（挂载 `/data/models` + 代码 + 我们的 env），验：
① 能否启动；② ruler 正确性；③ 单流 decode 是否从 17.89 提到 ~21。

---

## 16. 定量分解：新 MCCL 只改善了**固定延迟**，带宽一点没变（用户观察正确）

用 t = a + bytes/B 对四个栈的两点（5 KB / 16 MB）做最小拟合：

| 栈 | 固定延迟 **a** | 渐近带宽 **B** |
|---|---:|---:|
| 4.3.5 + MCCL 2.1.5 | **41.8 µs** | 31.0 GB/s |
| 4.3.10 + MCCL 2.1.10 | 40.0 µs | 30.9 GB/s |
| **5.1.0 + MCCL 2.3.0** | **24.2 µs** | 31.1 GB/s |
| 5.2.0 + MCCL 2.4.0 | 24.7 µs | 31.0 GB/s |

**读法：**
1. 新版把 **a 从 41.8 µs 砍到 24.2 µs（−42%）**——这是启动/协议/同步的固定成本；
2. **B 四个栈完全一样（31 GB/s）** ⇒ 物理通路没变，还是 **PCIe 5.0 x16 级别**（H2D 实测 57.4 GB/s 的 54%），
   **MTLink 仍然没被用上**；
3. 5 KB 的消息里**纯数据搬运只占 0.17 µs（0.39%）**，其余全是固定延迟 ⇒ decode 场景**只吃延迟改造的收益**；
4. 反过来，大消息（16 MB）**一点收益都没有**：若真走 MTLink（单链路 240 GB/s），16 MB 应是 **~70 µs**，
   现在 563 µs —— **8 倍差距全在"没用上 MTLink"这件事上**，这需要厂家解决（§5/§9.5）。

**对 decode 的换算（两种情形）**：
* 保守（只有 AR kernel 时间按比例降）：147 次 × (43.7→24.4) ⇒ 每步省 **2.8 ms** ⇒ 17.89 → **18.8 tok/s（+5%）**；
* 乐观（两 rank 的 lockstep 等待也同比减少）：AR 总代价 24 ms → ~14 ms ⇒ 17.89 → **21+ tok/s（+20%）**。
⇒ 真实值必须靠端到端实测（下一步：在 5.1 镜像里跑我们的 sglang）。

---

## 17. TileLang-MUSA 的版本更新（官方文档 + 仓库，2026-11-23 查）

来源：
* 官方文档（SDK 5.2.0）<https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/openlibs/kernel_dsl_compiler_stack/tilelang/>
* 旧仓库（已弃用，代码迁到新仓库）<https://github.com/MooreThreads/tilelang_musa>
* Day-0 新闻（0.1.8 成为 TileLang 官方主线 + 支持 DeepSeek-V4 TileKernels）<https://developer.mthreads.com/news/36>

### 版本线索
| 版本 | 状态 | 要点 |
|---|---|---|
| 0.1.6.post2+musa3 | 旧 release | 新增**高性能 DSA kernel**；TileLang 特性覆盖 >95% 测试用例 |
| 0.1.8+musa1 | 过渡 | “大体完备，待收尾后正式发布” |
| **0.1.8+musa.3** | **当前 release**（SDK 5.2.0 随包；我们 sgltest 里也是这个） | 见下"release 已有能力" |
| 0.1.9+musa.1 | develop / 开源分支 | 基于 TileLang 0.1.9，见下"新增" |

### 0.1.8+musa.3 → 0.1.9+musa.1 的**主要更新**（官方对比表整理）
1. **基础版本**：TileLang 0.1.8 → **0.1.9**，同步更多上游语法与运行时能力；
2. **Copy / TME**：新增 **`T.tma_copy` / `T.tma_store`**；**`T.copy` 不再接受 `barrier=`**
   （手动 barrier 必须走 `T.tma_copy(..., barrier=...)`）；完善 TMA/TME 路径与 cache policy 适用范围；
3. **GEMM/SQMMA**：完善 lowering、**SQMMA 指令选择**、`wg_wait=-1` + **`T.wait_sqmma()`**；
   补 MP22 FP16 GEMM 形状（M16N16K16、M8N32K16）测试；
4. **Pipeline / warp-specialize**：完善 producer-consumer 调度与 pipeline planning，
   增强 async copy / mbarrier / fallback barrier 稳定性；
5. **语言与算子 API**：新增 `T.transpose`、warp vote、buffer pointer、min blocks per SM、函数属性等；
6. **MUSA 模板/算子**：新增 **packed vector、FP4**、MP22 MMA 扩展、fused/accelerated pattern
   （如 `T.mul_half_float_to_bfloat16_x4`）；
7. **JIT/cache/runtime**：cache 原子写、后端 CMake、日志、C host codegen、Cython wrapper、TVM FFI 路径改进；
8. **测试/benchmark**：扩到 MP22/MP31 的 kernel/language/transform/cache/autotune/profiler，
   并更新 FA、DSA、**GDN**、Sparse MLA benchmark。

### 对我们的直接影响
* **升级 MUSA 到 5.2.0 不会换 TileLang 版本**：SDK 5.2.0 随包仍是 **0.1.8+musa.3**，与我们 4.3.5 环境相同；
* **0.1.9+musa.1 不能直接换**：它改了 `T.copy(barrier=)` 语义，我们 fork 里的 TileLang kernel
  （GDN 的 `causal_conv1d` 等）若用到该写法会**编译期报错**，需逐处改 `T.tma_copy`；
* **版本必须成对**：`tilelang 0.1.8+musa.3` 依赖厂家的 `tvm_ffi 0.1.9.post4+musa`；
  混用 PyPI 的 `tilelang 0.1.15` + 厂家 `tvm_ffi` ⇒
  `undefined symbol _ZN3tvm3ffi9ReprPrintERKNS0_3AnyE`（J145 的坑即此）。
