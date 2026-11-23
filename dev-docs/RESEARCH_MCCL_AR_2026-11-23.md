# 研究笔记：MCCL all-reduce 高延迟的根因（2026-11-23）

**结论先说**：MTLink 硬件在位且被识别（`mthreads-gmi topo`：全部 GPU 两两 **MT2**），
但**数据通路仍在走 PCIe**——原始 P2P D2D 拷贝只有 **31.0 GB/s**（= PCIe 4.0 x16 理论峰值），
MCCL all-reduce 大消息只有 **21.8 GB/s**，而 gmi 报告的链路带宽是 **1600 GBps**。
同时 MCCL 日志出现 `TOPO Detect Failed`。
⇒ **AR 的 46 µs 不是应用软件问题，是驱动/MCCL 拓扑识别与 P2P 通路问题**，需厂家介入。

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
| `mthreads-gmi -q -i 1` Link Bandwidth | **1600 GBps** | 驱动报告的链路带宽 |
| `can_device_access_peer(0,1)` | **True** | peer 映射可用 |
| **P2P D2D 拷贝 16 MB** | **31.0 GB/s** | = PCIe 4.0 x16 理论峰值 ⇒ **未走 MTLink** |
| MCCL all-reduce 5 KB | **46.4–48.5 µs** | 延迟主导 |
| MCCL all-reduce 16 MB | **21.8 GB/s** | 大消息带宽 |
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

### 2.2 带宽扫描（16 MB，均无改善）

`MCCL_MAX_NCHANNELS=16/32`、`MCCL_MAX_CTAS=32`、`MCCL_NTHREADS=512`、组合配置：全部 **21.7–22.0 GB/s**。

**⇒ 结论：这不是"没配对参数"，而是通路本身没走 MTLink。**

---

## 3. 与官方参考数字的差距

| 场景 | 官方数字 | 本机 | 差距 |
|---|---:|---:|---:|
| All-reduce 延迟（ring） | 53 µs（8 卡） | 46 µs（2 卡） | 同量级 ⇒ 我们跑的就是 ring |
| All-reduce 延迟（FC8/MTLink 全连接） | **7.8 µs** | 46 µs | **5.9×** |
| 链路带宽（gmi 报告） | 1600 GBps | 21.8 GB/s（MCCL） | **73×** |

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

