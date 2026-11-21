# BUG REPORT — Triton-MUSA 后端 fp8 `tl.dot` 只有 0.5–3.4 TFLOPS（同机 TileLang 可达 305 TFLOPS）

**状态**：已复现，可独立运行，结论确定
**报告日期**：2026-11-20
**报告人**：性能移植工作流（Qwen3.8-Flash-Next MXFP4 反向移植）
**复现脚本**：`dev-docs/repro/fp8_mma_musa_repro.py`（本仓库，自包含，无第三方依赖除 torch/triton/tilelang）

---

## 1. 一句话结论

在 **MTT S5000 + MUSA 4.3.5 + torch_musa 2.9.0 + Triton 3.2.0** 环境下，
`tl.dot` 的 **fp8(e4m3) 矩阵乘虽然数值完全正确（rel_err 3.4e-06），但吞吐只有 0.5–3.4 TFLOPS**，
比同一台机器、同一形状、同样预转换操作数的 **TileLang 实现（256–305 TFLOPS）慢 100–500 倍**。

⇒ 这不是硬件不支持、不是数值 bug、也不是 dtype 转换开销，而是
**Triton-MUSA 后端的 fp8 MMA lowering 未生成矩阵乘指令（疑似走标量/仿真路径）**。

---

## 2. 环境（精确版本）

| 项 | 值 |
|---|---|
| GPU | **MTT S5000** × 8（单卡 81920 MiB） |
| 驱动 | `mthreads-gmi 2.4.2`, **Driver Version 5.2.0-server** |
| MUSA SDK | **`/usr/local/musa-4.3.5`**（musa-4.3.5） |
| OS / kernel | Ubuntu 22.04.5 LTS / **5.15.0-105-generic** |
| Python | 3.10.12 |
| PyTorch | **2.9.0** |
| torch_musa | **2.9.0+571893f** |
| Triton | **3.2.0**（`/usr/local/lib/python3.10/dist-packages/triton`，含 `backends/mtgpu`） |
| TileLang | **0.1.8+musa.3**（MUSA 专用构建） |
| Docker 镜像 | `registry.mthreads.com/mcconline/inference/sglang:v0.5.12.post1-ph1-4.3.5-torch2.9.0-20260805`（digest `sha256:56fa61f14be373dd03e8fa70ca41a0ab33f0d5f39b3e01f3101dfbc4248525fe`） |
| 设备 target | `GPUTarget(backend='musa', arch=31, warp_size=32)` |

后端关键声明（`triton/backends/mtgpu/compiler.py`）：

```python
supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4nv")
allow_fp8e4nv = self.capability >= 31      # arch=31 → True（e4m3 并未被禁用）
```

即：**编译器声称支持 e4m3，arch 也满足门槛，但实测性能异常。**

---

## 3. 复现方法

```bash
# 容器内，任意一张空闲卡
MUSA_VISIBLE_DEVICES=0 python dev-docs/repro/fp8_mma_musa_repro.py

# 自定义规模
MUSA_VISIBLE_DEVICES=0 python dev-docs/repro/fp8_mma_musa_repro.py --M 8192 --N 8192 --K 8192
```

脚本做四件事：
1. 打印环境（OS/驱动/MUSA SDK/torch/triton/tilelang/target）；
2. 校验 Triton fp8 `tl.dot` 的**数值正确性**（与 `A.float() @ B.float()` 对比）；
3. 用**预转换**的 fp8/fp16 张量测 Triton 吞吐（排除 kernel 内转换的干扰）；
4. 用 TileLang 在同机、同形状、同 tile 配置下测对照吞吐。

---

## 4. 实测结果（4096³，预转换操作数，重复 10 次取均值）

### 4.1 数值正确性

```
[正确性] Triton fp8 dot rel_err = 3.444e-06      ← 数值正确
```

### 4.2 Triton

| dtype | tile | 时间 | 吞吐 |
|---|---|---|---|
| fp16 | 128x128x64 | 1.33 ms | **103.7 TFLOPS** |
| **fp8** | 128x128x64 | **252.52 ms** | **0.5 TFLOPS** ❌ |
| fp16 | 128x256x64 | 5.08 ms | 27.1 TFLOPS |
| **fp8** | 128x256x64 | **41.01 ms** | **3.4 TFLOPS** ❌ |
| fp16 | 256x128x64 | 6.78 ms | 20.3 TFLOPS |
| **fp8** | 256x128x64 | **64.66 ms** | **2.1 TFLOPS** ❌ |

### 4.3 TileLang（同机同形状同 tile）

| dtype | tile | 时间 | 吞吐 |
|---|---|---|---|
| fp16 | 128x128x64 | 1.00 ms | 137.5 TFLOPS |
| **fp8** | 128x128x64 | **0.54 ms** | **256.2 TFLOPS** ✅ |
| fp16 | 128x256x64 | 0.89 ms | 154.9 TFLOPS |
| **fp8** | 128x256x64 | **0.50 ms** | **275.7 TFLOPS** ✅ |
| fp16 | 256x128x64 | 0.72 ms | 189.7 TFLOPS |
| **fp8** | 256x128x64 | **0.45 ms** | **305.3 TFLOPS** ✅ |

### 4.4 差异汇总

| | Triton | TileLang | 倍率 |
|---|---|---|---|
| fp8 (128x128x64) | 0.5 TFLOPS | 256.2 TFLOPS | **512×** |
| fp8 (128x256x64) | 3.4 TFLOPS | 275.7 TFLOPS | **81×** |
| fp8 (256x128x64) | 2.1 TFLOPS | 305.3 TFLOPS | **145×** |
| fp16 (128x128x64) | 103.7 | 137.5 | 1.3× |
| fp16 (256x128x64) | 20.3 | 189.7 | **9.3×**（Triton tile 选择也偏低）|

---

## 5. 分析

1. **不是数值 bug**：rel_err 3.4e-06 ⇒ fp8 的转换与累加语义是对的。
2. **不是 dtype 转换开销**：操作数已预转换为 `torch.float8_e4m3fn`，kernel 内只用 `tl.load` + `tl.dot`。
3. **不是硬件不支持**：同机 TileLang fp8 达 305 TFLOPS。
4. **不是 tile 配置问题**：三组 tile 下 Triton fp8 全部在 0.5–3.4 TFLOPS 区间，
   与 tile 无关的"恒定慢 2 个数量级"更像**降级路径**（标量 FMA 仿真 / 逐元素展开）。
5. 旁证：`tl.dot` 用 **fp8e5(e5m2)** 时，我们的测试进程直接崩溃（未捕获到 Python 异常，
   疑似非法指令或断言），说明该分支可能未完整实现。

**推断**：`triton/backends/mtgpu` 的 fp8 `tl.dot` lowering 没有落到 MUSA 的 `mma` 指令，
可能是：
- `allow_fp8e4nv` 虽为 True，但 dot 的 LLVM/MLIR lowering 缺少 fp8 的 MMA intrinsic，退化为 FMA；
- 或 fp8 的 layout/`dotOperand` 转换不支持，触发 fallback。

**建议排查入口**：
1. `TRITON_KERNEL_DUMP=1 TRITON_ALWAYS_COMPILE=1` 导出该 kernel 的 TTIR/TTGIR/LLVM/汇编，
   检查是否出现矩阵乘指令（对比同形状 fp16 的产物）。
2. 在 `triton/backends/mtgpu` 内检索 fp8 相关的 `DotOp`/`mma` lowering 分支。
3. 对照 TileLang 生成的 MUSA 汇编（它显然走通了），确认目标指令形态。

---

## 6. 对我们项目的影响

- 我们已改用 **TileLang** 实现性能关键路径，decode 主链路不受影响。
- 若上游修复该 lowering，则 fp8 可再获得约 2–3× 的理论算力空间（对带宽受限的 decode 收益有限，
  但对 prefill/大 batch 意义明显）。
- 我们同时观察到 **Triton fp16 在某些 tile 下也比 TileLang 慢 9×**（20.3 vs 189.7），
  建议一并检查 tile/pipeline 选择策略。

---

## 7. 附：本报告的原始输出（节选）

```
OS          : Linux-5.15.0-105-generic-x86_64-with-glibc2.35
python      : 3.10.12
torch       : 2.9.0
torch_musa  : 2.9.0+571893f
triton      : 3.2.0 ( /usr/local/lib/python3.10/dist-packages/triton )
mtgpu opts  : supported_fp8_dtypes= ('fp8e5', 'fp8e4nv')
tilelang    : 0.1.8+musa.3
musa sdk    : /usr/local/musa-4.3.5
driver      : mthreads-gmi:2.4.2           Driver Version:5.2.0-server
gpu         : 0    MTT S5000            |00000000:03:00.0    |0%    404MiB(81920MiB)
docker img  : registry.mthreads.com/mcconline/inference/sglang:v0.5.12.post1-ph1-4.3.5-torch2.9.0-20260805
target      : GPUTarget(backend='musa', arch=31, warp_size=32)

[正确性] Triton fp8 dot rel_err = 3.444e-06
-- Triton --
  fp16 tile=128x128x64:     1.33 ms     103.7 TFLOPS
  fp8  tile=128x128x64:   252.52 ms       0.5 TFLOPS
  fp16 tile=128x256x64:     5.08 ms      27.1 TFLOPS
  fp8  tile=128x256x64:    41.01 ms       3.4 TFLOPS
  fp16 tile=256x128x64:     6.78 ms      20.3 TFLOPS
  fp8  tile=256x128x64:    64.66 ms       2.1 TFLOPS
-- TileLang --
  fp16 tile=128x128x64:     1.00 ms     137.5 TFLOPS
  fp8  tile=128x128x64:     0.54 ms     256.2 TFLOPS
  fp16 tile=128x256x64:     0.89 ms     154.9 TFLOPS
  fp8  tile=128x256x64:     0.50 ms     275.7 TFLOPS
  fp16 tile=256x128x64:     0.72 ms     189.7 TFLOPS
  fp8  tile=256x128x64:     0.45 ms     305.3 TFLOPS
```

---
---

# BUG REPORT #2 — MCCL：LL128 系列协议**完全不搬运数据**；SIMPLE 只有 15–22 GB/s（MTLink 可达 224 GB/s）

**状态**：已复现，可独立运行，结论确定
**报告日期**：2026-11-22
**复现脚本**：`tools/check_mccl.py`（数值）、`dev-docs/repro/mccl_ar_bench.py`（速度/抖动）、
`dev-docs/repro/mccl_ar_via_broadcast.py`（broadcast 是否搬数据）

---

## 1. 一句话结论

在同一台 **MTT S5000 × 8 + 驱动 5.2.0-server** 的机器上，MCCL 的
**`MCCL_PROTOS=1(LL128) / 4(COLLNET_LL128) / 8(FCX_SIMPLE) / 16` 四个协议族
对所有集合通信（`all_reduce` / `broadcast` / `all_gather`）都不搬运任何数据**，
表现为"极快"（21 MB 只要 0.098–0.153 ms，看起来 224 GB/s），实际结果就是本地 buffer；
唯一能用的 **`MCCL_PROTOS=2`（RING_SIMPLE）只有 15–22 GB/s**，
而同一对 GPU 的 MTLink 能力是 **224 GB/s**（由 LL128 广播的耗时反推）。

---

## 2. 硬件事实：本机有 MTLink（不是只有 PCIe）

```
$ mthreads-gmi topo -m        # Legend 原文
MTx = Topology path that is a bonded set of x MTLinks.
```

GPU0..GPU7 两两之间均显示 **`MT2` = 2 条 bonded MTLink**。
（注意 `mthreads-gmi -q` 里的 `PCIe Generation: Max 5 / Current 5, Link Width 16x`
是**主机侧**链路，不是卡间链路。）

实测（84 MB，`dev-docs/repro/musa_link_bw.py`）：

| 路径 | 带宽 |
|---|---:|
| H2D（pin 内存） | 55.2 GB/s |
| D2H | 53.9 GB/s |
| torch `copy_` 跨卡（P2P） | **34.5 GB/s** |
| MCCL `all_reduce` @PROTOS=2（21 MB） | 15–22 GB/s |

⇒ 连 torch_musa 的跨卡 `copy_` 也只跑到 PCIe 量级，**没有用上 MT2**。

---

## 3. 缺陷 1：LL128/COLLNET_LL128/FCX_SIMPLE/PROTOS=16 **不搬数据**

### 3.1 数值证据（`tools/check_mccl.py`）

用解析可验证的输入：`rank0 = x`、`rank1 = -x` ⇒ `all_reduce` 必须逐位为 0。

```
MCCL_PROTOS=1 : 512B/4KB/64KB/512KB/2MB/8MB/20MB 全部 err = max|x|
MCCL_PROTOS=4 : 同上
MCCL_PROTOS=8 : 同上
MCCL_PROTOS=16: 同上
MCCL_PROTOS=2 : 全部 0.000e+00  PASS
```

两种用例的误差**完全相等**（`err(|sum=0|) == err(|sum=2x|)`）⇒ 返回的就是本地 buffer。

### 3.2 broadcast 也不搬（排除"只有 reduce 坏"的解释）

`dev-docs/repro/mccl_ar_via_broadcast.py`，同一进程内重复 3 次，rank0 侧打印：

```
PROTOS=1:
  all_reduce[0]        = 1.0   (应为 3.0)
  2×broadcast+add[0]   = 2.0   (应为 3.0)   ← 1.0+1.0 = 自己加自己
PROTOS=2:
  all_reduce[0]        = 3.0   ✅
  2×broadcast+add[0]   = 3.0   ✅
```

`2×broadcast+add = 自己+自己` 说明 **LL128 下的 `broadcast` 同样没有把对端数据搬过来**。

> 陷阱提示：如果只在 rank0 上校验 `broadcast(x, src=0)`，rank0 的值本来就对，
> 会误判成"广播正确"。必须在**接收方**（rank1）或用"两个 rank 值不同"的用例校验。

### 3.3 速度（21 MB，120 次采样，`mccl_ar_bench.py`）

| PROTOS | p50 | "带宽" |
|---|---:|---:|
| 0（默认） | **8.84 ms** | 2.4 GB/s |
| 2（SIMPLE） | 1.00–2.02 ms | 15–22 GB/s |
| 1 / 4 / 8 | 0.096–0.098 ms | 213–224 GB/s（假） |
| 16 | 0.153 ms | 137 GB/s（假） |
| 32 | 启动即崩 | — |

### 3.4 影响

* 任何依赖 MCCL LL128 的负载会**静默得到错误结果**（自洽性检查测不出来，只有语义/数值校验能发现）；
* 我们踩过的实际后果：开 LL128 后模型总结退化成两个汉字（见 `dev-docs/JOURNAL.md` J19–J20）；
* `MCCL_PROTOS=0`（默认）虽然正确但慢到 **8.84 ms/21 MB**，
  服务内实测 ~11.6 ms/次 ⇒ 4096 token prefill 从 3533 tok/s 掉到 **1799.6 tok/s**。

---

## 4. 缺陷 2：SIMPLE 的带宽只有 MTLink 的 1/10，且抖动大

* MTLink 能力（由 LL128 广播 0.098 ms / 21 MB 反推）：**224 GB/s**；
* SIMPLE 实测：**15–22 GB/s**；同一尺寸在不同进程/上下文里会在 **1.0 ↔ 2.0 ms** 之间成倍跳动；
* 调 `MCCL_MAX_NCHANNELS=8` / `MCCL_NTHREADS=512` / `MCCL_BUFFSIZE=8M` 均无改善；
* `MCCL_DEBUG=INFO` 显示它确实走的是直连 P2P：
  `Channel 00 : 0[24000] -> 1[44000] via P2P/IPC/read`，`4 coll channels, 4 p2p channels`。

⇒ 传输路径是对的，**带宽利用率只有 ~7–10%**。

---

## 5. 缺陷 3（相关）：TileLang/tvm_ffi 不允许 kernel 访问对端显存

想绕开 MCCL 自写 transport 时遇到：

```
RuntimeError: kernel main input Dst device_id expected 0, but got 1
```

即 launch 适配器按 `tensor.device_id` 校验，禁止把**对端显存**的 tensor 传给本卡 kernel。
而 MUSA 的 UVA + peer access（`torch.musa.can_device_access_peer(0,1) == True`）本身
是支持这种访问的，所以这是**软件层面的限制**，不是硬件限制。

---

## 6. 复现步骤

```bash
# 1) 数值（每个协议单独一次启动）
for p in 1 2 4 8 16; do
  MCCL_PROTOS=$p MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 \
    --master_port=$((29900+p)) tools/check_mccl.py
done

# 2) 速度/抖动
MUSA_VISIBLE_DEVICES=1,2 MCCL_PROTOS=2 torchrun --nproc_per_node=2 \
  dev-docs/repro/mccl_ar_bench.py --iters 120 --sizes 10485760

# 3) 链路能力对照（H2D / D2H / P2P copy / 多流）
MUSA_VISIBLE_DEVICES=1,2 python3 dev-docs/repro/musa_link_bw.py
```

---

## 7. 建议上游修复优先级

1. **LL128 系不搬数据**（正确性缺陷，最严重，且静默）；
2. **SIMPLE 带宽只有 MTLink 的 1/10**（性能缺陷，直接影响 TP 推理吞吐）；
3. **torch_musa 跨卡 `copy_` 只跑到 34.5 GB/s**（同样没用上 MT2）；
4. **TileLang launch 的 `device_id` 校验** 允许 peer tensor（或提供显式开关）。

---

## 8. 追加实测（2026-11-22 00:40）：**用户 kernel 的 peer 访问只跑到 PCIe 速度**

想绕开 MCCL 自写 transport，做了三件事并全部实测：

### 8.1 绕过 TileLang 的 `device_id` 校验

`tilelang.jit(execution_backend="cython")` **不会**校验 `device_id`（默认的 tvm_ffi 会）：
`backend="cython"` 时 peer tensor 可以被传进 kernel，但**必须先显式启用 peer access**，
否则直接 `MUSA error: an illegal memory access`。

### 8.2 用 ctypes 启用 peer access（含 MTLink 交错模式）

`/usr/local/musa-4.3.5/include/driver_types.h` 里定义了：

```
musaPeerAccessDefault                0x00
musaPeerAccessUnidirInterleaved      0x01   (mtlink/pcie ratio 9:55)
musaPeerAccessBidirInterleaved       0x02   (mtlink/pcie ratio 1:3)
musaPeerAccessHeteroInterleaved      0x03
musaPeerAccessHeteroBidirInterleaved 0x04
```

`libmusart.so` 导出 `musaDeviceEnablePeerAccess(int peer, unsigned int flags)`，可用 ctypes 直接调：

```python
import ctypes
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")
rt.musaDeviceEnablePeerAccess(1, 0x02)      # rc=0 表示成功
```

### 8.3 结果：**五种模式带宽完全一样，都是 PCIe 速度**

| flags | kernel peer 0→1 | kernel peer 1→0 | torch `copy_` |
|---|---:|---:|---:|
| 0x00 | 27.9 GB/s | 35.2 GB/s | 31.4 GB/s |
| 0x01 | 27.9 | 35.1 | 31.4 |
| 0x02 | 27.9 | 35.2 | 31.4 |
| 0x03 | 28.2 | 35.5 | 31.5 |
| 0x04 | 27.9 | 35.1 | 31.4 |
| （对照）同卡 kernel 拷贝 | **253–263 GB/s** | | |

⇒ **MTLink 交错模式对本机无效**：无论哪个 flag，用户态 kernel 的 peer 读写都停在
28–35 GB/s（PCIe5 x16 量级），而同卡拷贝有 253 GB/s，说明限制在**跨卡路径**而非 kernel 本身。

### 8.4 对"自写 transport 可提速 10–20×"这一预期的更正

* 先前算出的"MTLink 224 GB/s"来自 **LL128 广播的耗时**，而 LL128 被证明**根本不搬数据**
  （见缺陷 1）⇒ 该数字**不能**作为 MTLink 能力证据，撤回；
* 现在唯一可信的跨卡带宽上界是：torch `copy_` 31–35 GB/s、用户 kernel peer 28–35 GB/s、
  MCCL SIMPLE all-reduce **42 GB/s wire**（21 MB / 1.0 ms，等效 21 GB/s）；
* ⇒ **自写 kernel transport 不会比 MCCL SIMPLE 更快**（后者已经是目前最快的可用路径），
  该方向到此为止，除非上游能让 MTLink 真正参与寻址。

---

## 9. 缺陷 4（2026-11-22）：sglang 的 `MusaJitCustomAllreduce` **也不做归约**

### 9.1 现象

启动日志里一直有这一行（异常消息是**空**的，很容易被忽略）：

```
Setup Custom allreduce failed with . To silence this warning, specify --disable-custom-all-reduce explicitly.
```

原因链（都在 `custom_all_reduce.py` / `parallel_state.py` 里）：

1. `dispatch_custom_allreduce()` 在 MUSA 上只有 `envs.SGLANG_MUSA_USE_JIT_ALL_REDUCE.get()` 为真才返回
   `MusaJitCustomAllreduce`；
2. 而 **`envs.SGLANG_MUSA_USE_JIT_ALL_REDUCE` 这个属性在 `environ.py` 里根本不存在**
   （`getattr` 都不存在，实测 `exists: False`）⇒ 条件不成立，继续往下走；
3. 接着 `if _is_cuda: ... ; assert _is_hip` ⇒ MUSA 上 **bare assert 失败（消息为空）**，
   被 `parallel_state` 的 `except Exception` 捕获 ⇒ 打出上面那行空消息；
4. 于是**所有 all-reduce 都退回 MCCL**（包括 decode 只有 5 KB 的那些）。

### 9.2 打开它确实快，但结果错

把开关改成直接读环境变量（`SGLANG_MUSA_USE_JIT_ALL_REDUCE=1`）后：

| 指标 | MCCL（原） | JIT custom AR | 变化 |
|---|---:|---:|---:|
| prefill 4096 | 3533.6 tok/s | **3827.9** | +8.3% |
| decode | 12.53 tok/s | **15.97** | +27.5% |

但**语义闸门失败**（真实源码总结退化成重复词）。隔离校验（`dev-docs/repro/musa_custom_ar_numcheck.py`）：

```
rank0 = x, rank1 = 2x，期望 3x，与 MCCL 结果比较：
   2560 (decode) : used=True max_err=7.375e+00 rel=6.667e-01 MISMATCH
   2.6M (prefill): used=True max_err=1.034e+01 rel=6.673e-01 MISMATCH
   10M           : used=True max_err=1.000e+01 rel=6.667e-01 MISMATCH
```

`rel = 2/3` 恰好等于"结果 = 自己那份（x）而不是 x+2x=3x"⇒ **kernel 没有把对端的贡献加进来**。

### 9.3 结论

* MUSA 上目前**没有任何可用的快速 all-reduce**：
  MCCL 的 LL128 系不搬数据（缺陷 1）、`MusaJitCustomAllreduce` 不归约（本缺陷）、
  MCCL SIMPLE 是唯一正确实现但只有 15–22 GB/s / 每次 0.2–0.8 ms；
* 因此 `SGLANG_MUSA_USE_JIT_ALL_REDUCE` 必须保持**关闭**（本仓库已把它做成读环境变量、默认关，
  并在 `JOURNAL.md` J39 记录了打开后的实测数据，避免后人再被"+27% decode"诱惑）；
* 建议上游修 `MusaJitCustomAllreduce`（或至少让 dispatch 在 MUSA 上给出明确报错，
  而不是 bare assert 的空消息）。

---

## 10. 缺陷 5（2026-11-22）：对 **IPC 映射的对端显存**做原子操作**静默无效**

写自制 all-reduce 时逐级验证（`dev-docs/repro/musa_ar_stage_debug.py`）：

| 阶段 | 内容 | 结果 |
|---|---|---|
| 1 | kernel 用普通 `tl.store` 把数据写进 **IPC 映射过来的对端显存** | ✅ 到达（got=2.0, expect=2.0） |
| 2 | kernel 用 `tl.atomic_xchg` 把 seq 写进 **IPC 映射的对端 flag** | ❌ **完全不生效**（flag 仍为 0） |
| 3 | 自旋循环本身（host 预置 flag） | ✅ 立即退出（迭代 0），说明 `while` + `volatile load` 能编译能跑 |
| 4 | 真实跨 rank 等待 | ❌ 300/300 失败，且出现过 462 ms 的自旋超时 |

### 结论

* 跨进程 peer 访问必须走 IPC handle（`musaIpcGetMemHandle` / `musaIpcOpenMemHandle`，
  句柄是**按值**传的 64 字节结构体；注意两个进程的 `data_ptr()` 在 UVA 下会撞成同一个值，
  直接传地址会"写到自己"）；
* **普通 store 到映射内存有效，但原子操作无效**（`atomic_xchg`/`atomic_add` 静默无效）；
* 用普通 store 当 flag（`dev-docs/repro/musa_ar_plainstore.py`）也**不可靠**：
  连续 300 次与 MCCL 对拍 **300/300 不一致**（跨 PCIe 写序没有 fence 保证）。

⇒ 在现有 MUSA 软件栈上**无法安全地自研 all-reduce**：没有可用的跨设备原子操作，
就没有可靠的单边 flag 协议。TP=2 的正确解只能是 MCCL SIMPLE。

> 这三条（IPC 映射可用 / 映射内存原子无效 / 写序不可靠）建议一并上报，
> 它们直接决定"能不能在 MUSA 上写自定义集合通信"。
