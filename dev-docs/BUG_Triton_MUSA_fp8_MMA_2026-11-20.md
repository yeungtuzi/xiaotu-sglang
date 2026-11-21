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
