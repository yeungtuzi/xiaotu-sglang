# Qwen3.8-Flash-Next-MXFP4 @ MUSA S5000（TP=2）— 最终报告（2026-11-22）

工作树：`repos/xiaotu-sglang`（本地为唯一真源）· 运行环境：container `sgltest`
· 目标机：worker32093，GPU1/2，TP=2 · 模型：`/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`

---

## 1. 交付结果（官方口径：预热 2 + 5 次去最高最低取均值）

| prompt | prefill tok/s | decode tok/s |
|---|---:|---:|
| 1700 | 2590.9 | 12.80 |
| 4096 | **3553.9** | 12.42 |
| 8192 | **3970.9** | 12.52 |

* 本会话起点（同配置）**1710 tok/s @4096** ⇒ **2.08×**；
* **decode 档位**（开 MTP 3 步）：**22.5–23.2 tok/s**（1.8×），代价 prefill −7.6%。

## 2. 正确性（三闸门，全部当场复核）

| 闸门 | 结果 |
|---|---|
| `tools/ruler.py` C1 确定性 / C2 因果 / C3 prefill↔decode | **0.0 / 0.0 / 0.0 PASS** |
| 语义闸门（真实 sglang 源码 4294 token 总结） | **正确**（模块性质、imports、`_is_cuda = is_cuda()`、环境检测等要点均准确） |
| 误差界（历史轮次） | 权重还原 rel=0；MoE fp8 路径 rel=2.95e-03（未采用） |

> 教训（本会话反复验证）：**MCCL 协议、MoE tile 配置、以及"自定义通信实现"都能骗过 ruler**，
> 只有语义闸门能发现。任何影响数值的改动都必须过语义闸门。

## 3. 本会话新增的关键结论（每条都有实测与复现脚本）

### 3.1 卡间通信（最大的一块，且已被证明是硬成本）

| 结论 | 证据 |
|---|---|
| 本机 **有 MTLink**（`MTx = bonded set of x MTLinks`，GPUs 间为 `MT2`） | `mthreads-gmi topo -m` Legend |
| 但 `-q` 里的 `PCIe Gen5 x16` 是主机侧；实测 H2D 55.2 / D2H 53.9 GB/s | `dev-docs/repro/musa_link_bw.py` |
| MCCL `PROTOS=1/4/8/16`（LL128 系）**完全不搬运数据**（不是"算错"，是"没搬"） | `tools/check_mccl.py` + 重复实验 |
| MCCL `PROTOS=0`（默认）**8.84 ms/21 MB**（服务内 ~11.6 ms）⇒ prefill 砍半（1799 vs 3533） | `mccl_ar_bench.py` + 服务内实跑 |
| MCCL `PROTOS=2`（SIMPLE）是**唯一正确**且已在链路极限附近（20.9 GB/s 有效 / 42 GB/s wire） | 同上 |
| sglang 的 `MusaJitCustomAllreduce` **也不做归约**（rel=2/3，只返回自己那份） | `dev-docs/repro/musa_custom_ar_numcheck.py` |
| 自制 AR：IPC 映射可用，但**映射内存上的原子操作静默无效**；纯 store 当 flag 300/300 错误 | `musa_ar_stage_debug.py` / `musa_ar_plainstore.py` |

⇒ **TP=2 的 all-reduce 成本（约 24% prefill、25% decode）无法降低**。

### 3.2 MoE fp8（不可行，三条路都算死）

| 方案 | 成本 | 结论 |
|---|---|---|
| 每次前向解包到 scratch | 4.10 ms/层 但每层每次 prefill 重做（≈137 ms，而 GEMM 仅 ~120 ms） | ❌ |
| 全层 fp8 常驻 | 100 GB（余量 43 GB） | ❌ |
| 融合解包（v1/v2） | 14–18 TFLOPS（纯 fp8 是 215） | ❌ |

### 3.3 其它被排除的旋钮

prefill CUDA graph（`full`/`breakable` 都因 QSA 不可用）、`--enable-single-batch-overlap`、
`--enable-two-batch-overlap`、`--enable-scattered-sconv`、`--speculative-adaptive`（缺 `config_bag(spec)`）、
投机 `topk=2`（`NotImplementedError`，只支持 topk=1）。

### 3.4 投机解码档位（已封闭）

steps 2/3/5 → decode 19.88 / **22.52** / 16.19 tok/s；topk 只能 1；adaptive 未移植。

## 4. 时间去哪了（prefill，kernel 级，实测）

| 项 | 占比 | 状态 |
|---|---:|---|
| MCCL all-reduce | ~24% | 硬成本（唯一正确协议） |
| MoE（bf16 vendor GEMM，int4 展开） | ~22% | 栈上限 |
| 156 个 block-FP8 投影 | 3.8% | 已确认走 fp8 tensor core |
| `_gemv`（疑 PLE gather/投影） | ~14%（decode 窗口） | 未归因完 |
| `aten::cat` + 逐元素 glue | ~9% | 可融合，收益 <3% |
| `musa_topk_softmax` | 2.5% | 可考虑融合 |

## 5. 复现与操作手册

```bash
# 正确基线（开服务）
ENVFILE=tools/envs/correct.env tools/launch.sh <tag> --page-size 64 --disable-radix-cache \
  --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1
# decode 档位：追加 --speculative-algo NEXTN --speculative-num-steps 3 \
#   --speculative-eagle-topk 1 --speculative-num-draft-tokens 4  （bs-decode 改 4）

# 三闸门
python3 tools/runpy.py tools/ruler.py --files data/ids_src.json --timeout 800 -- --ids ids_src.json --len 51 60
python3 tools/rc.py 'cd /home/mccuseradmin/s5000/transfer && python3 sum2.py'

# 通信自检（换驱动/换 MCCL 版本后**必跑**）
for p in 1 2 4 8 16; do MCCL_PROTOS=$p MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 \
  --master_port=$((29900+p)) tools/check_mccl.py; done
```

* **容器事故恢复**：`docker ps --filter name=sgltest` 若不在跑 → `docker start sgltest`
  （容器不会被删除，不要 `docker run` 重建）。

## 6. 文档索引

| 文件 | 内容 |
|---|---|
| `dev-docs/JOURNAL.md` | J1–J44，逐轮记录（含每次实测数字与失败原因） |
| `dev-docs/KERNEL_AB_TILELANG.md` | kernel A/B 台账、MUSA 缺失算子清单、被否定的所有方向 |
| `dev-docs/BUG_Triton_MUSA_fp8_MMA_2026-11-20.md` | 给上游的 5 个缺陷（Triton fp8 dot、MCCL 协议不搬数据、SIMPLE 带宽、device_id 校验、映射内存原子无效） |
| `dev-docs/repro/*.py` | 全部复现脚本（GEMM A/B、MoE fp8、IPC AR、链路带宽、协议数值校验…） |
| `tools/check_mccl.py` | 一条命令验证某 MCCL 协议是否真的在归约 |

## 7. 若要继续提速（按证据排序）

1. **报上游修 MCCL**：LL128 系不搬数据、SIMPLE 只有 MTLink 的 1/10、映射内存原子无效
   —— 这三条直接封死了 TP 推理的天花板；
2. 补齐 `config_bag(spec)` 让 adaptive 投机可用（可望"prefill 快 + decode 快"兼得）；
3. glue 融合 + `topk_softmax` 融合（合计约 3–5%）；
4. `_gemv`/PLE 归因（需要能构造"纯 prefill"的 profile 窗口，或换一种归因手段）。
