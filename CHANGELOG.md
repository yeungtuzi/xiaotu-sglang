# 更新日志

遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本。

## [0.1.0] - 2026-11-24

首个可用版本：在 2×MTT S5000（MUSA）上用 SGLang 跑通 **Qwen3.8-Flash-Next-MXFP4**
（TP=2，权重全驻留 GPU），并在 **MUSA 5.2.0 + MCCL 2.4.0** 干净栈上完成正确性与性能验证。

### 新增（Added）

- **MXFP4 数据格式支持**（专家权重 `W4A8_MXFP4_FP8`，group 32）：反量化路径、量化方法注册、
  权重加载与形状校验全部本地实现；MXFP4→FP8 的 LUT 位操作展开实测 **0 误差**（6,553,600 元素）。
- **Qwen3.8-Next-Flash 模型移植**：48 层（36 层 GDN 线性注意力 + 12 层 QSA 稀疏注意力）、
  MoE E=512/topk=10、24 q head / 2 kv head、head_dim 256、vocab 248,320、1 层 MTP。
- **QSA 自研内核**：split-K 解码注意力 + 单行 top-k（`qfnmx_topk_single_row` 31 µs，
  替代厂商 `fast_topk` 218 µs）+ packed decode；合计 **−10.3 ms/步**。
- **全图 decode 捕获**（`--cuda-graph-backend-decode full`），含自研 ctypes kernel 的图内可捕获修复。
- **PLE（pinned-memory expert offload）** 路径与 n-gram/SC 前缀匹配。
- **工具链**：ruler 正确性探针（C1/C2/C3）、语义闸门（`tools/semgate.py`）、
  并发解码扫描（`tools/bench_bs.py`，边际法剥离 prefill）、MCCL/AR 延迟-带宽标定
  （`dev-docs/repro/mccl_bench_thr.c`）。

### 变更（Changed）

- **整体升级到 MUSA 5.2.0 + MCCL 2.4.0**，并以独立镜像 `xiaotu/sglang-musa52:v1` 与旧栈**完全隔离**：
  torch **2.11.0.post2+musa5.2.0**（厂商 wheel）、torch_musa 2.11.0.post2、muDNN 3.4.0、
  Triton-MUSA 3.6.0、sglang-kernel **0.4.2.post2（源码编译）**、TileLang-MUSA 0.1.8。
- MCCL 的 **5 KB all-reduce 固定延迟 42.0 → 24.9 µs（−41%）**，渐近带宽四代恒定 31 GB/s
  （`t = a + bytes/B` 拟合：a 41.8 → 24.7 µs）。
- 依赖硬约束：`transformers==5.6.0`、`numpy==1.26.4`（写进镜像，勿随手升级）。

### 修复（Fixed）

- **并发 bs≥3 崩溃**（`repeats can not be negative` / `_assert_async` 边界失败 / 挂死）：
  根因是「5.x 运行时 + 4.3.5 编的厂家 `.so`」的 ABI 混用造成内存破坏，全 5.2 原生编译后消失。
- **"16K prefill 必须 `--chunked-prefill-size 8192`"** 的旧结论作废：`32768` 下 16K 稳定 3,732 tok/s。
- QSA 空批次崩溃、容量断言改 readback、`configs/qwen3_asr.py` 的 AutoConfig 注册加保护。

### 性能（TP=2，GPU1/2）

| 指标 | 4.3.5 基线 | 0.1.0（5.2 干净栈） |
|---|---:|---:|
| 单流 decode | 17.89 tok/s | **18.5 tok/s** |
| MTP 单流 | 23.40 tok/s | **31.0 tok/s**（+33%） |
| 纯 decode 并发 128 | 511.9 tok/s | **567.8 tok/s**（+11%） |
| 纯 decode 并发 192（峰值） | 651.6 tok/s | **695.6 tok/s**（+6.8%） |
| 纯 decode 并发 256 | 535.4 tok/s | **578.7 tok/s**（+8%） |
| prefill 1K / 4K / 16K | — | **2,145 / 3,328 / 3,732 tok/s** |

正确性：ruler **C1 = 0.0**（非 MTP 与 MTP 均通过）+ 语义闸门通过。
（C2/C3 对稀疏注意力模型不适用，见 `dev-docs/JOURNAL.md` J143。）

### 已知问题（Known issues）

见 `README.md` 的「遗留问题」8 项，主要包括：厂商 pip 源 403（拿不到官方 sglang-kernel/MATE/TileLang wheel）、
`mate`/`compressed_tensors`/FA3/`deep_gemm` 缺失（已改为"缺失即跳过"）、MTLink 未被使用（带宽仍 31 GB/s）、
kernel 内 AR（LSA/Window）未验证、MTP 在 bs≥16 退化。

### 复现

```bash
# 1) 镜像与容器
docker start sgl52run        # 镜像 xiaotu/sglang-musa52:v1（TP=2，GPU1/2）
# 2) 启动（非 MTP）
docker exec sgl52run bash -c "LOG=/h/probe/x.log bash /h/run52.sh"
# 3) 正确性 + 基准
docker exec sgl52run bash -c "cd /h && python3.10 ruler.py --ids /h/transfer/ids_src.json --len 512 1024"
docker exec sgl52run bash -c "cd /h && python3.10 bench_bs.py 31004 /h/transfer/ids_src.json --bs 1 4 8 16 32 64 128 192 256"
```

构建细节见 `README.md`「MUSA 5.2.0 + MCCL 2.4.0 升级」；逐轮实验记录见 `dev-docs/JOURNAL.md`（J1–J152）。

[0.1.0]: https://github.com/yeungtuzi/xiaotu-sglang/releases/tag/v0.1.0
