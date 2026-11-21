# xiaotu-sglang

在摩尔线程 **MTT S5000（MUSA）** 上用 **SGLang** 引擎跑 `qfn-mxfp4`
（`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，TP=2，权重全驻留 GPU、全部计算在 GPU 上）的工程线。

> 与 `repos/xiaotu-llm`（ds41f 的混合推理线）**互相独立**，章程不同，见 `AGENTS.md`。

## 目标与现状

| 指标 | 目标 | 当前最好（实测） | 备注 |
|---|---:|---:|---|
| prefill | > 4,000 tok/s | **1,983 tok/s** | QSA 配置补丁 + fp8 MoE |
| decode（长输出） | > 500 tok/s | **7.9 tok/s**（168 ms/步，outlen=8 档） | N=1024 口径见报告 §12.16 |

口径：15K 载荷 + `max_tokens=min_tokens=N` + `ignore_eos` + salt + warmup（`docs/BENCH_PROTOCOL.md` §2）。

## 目录

| 路径 | 内容 |
|---|---|
| `dev-docs/REPORT_QWEN38_SGLANG_MUSA_2026-11-17.md` | 主报告（append-only，§1–§17），含每项实测依据 |
| `patches/` | 对 sglang fork 的 unified diff（QSA 配置/空批次/容量断言、计时埋点、PLE 图保护、fast MoE 分派）与新增内核全文 |
| `probe/` | 独立探针：fp8 展开与带宽标定、图捕获、MoE 原型、反汇编 |
| `scripts/` | 启动（`launch_nocache.sh` / `launch_fm2.sh`）、基准（`pref_only.sh` / `measure_both.sh` / `final_bench.sh`）、质量检查 |
| `AGENTS.md` | 项目章程、环境硬事实、方法纪律、运维纪律 |

## 已确认的硬事实（摘要）

- **硬件不弱**：FP8 峰值 1000 TFLOPS（厂商标称），厂商 fp8 GEMM 实测 **703 TFLOPS**；bf16 GEMM 374–397 TFLOPS；GEMV 满带宽（1,278–1,297 GB/s）。
- **Triton 弱**：`tl.dot` bf16 90–95 TFLOPS、fp8 74 TFLOPS（都发 SQMMA），且 fp8 + `num_stages≥3` 会非法访存。
- **MXFP4→FP8 可无损展开**：LUT 位操作（每字节 1 次查表出 2 个 fp8 字节），6,553,600 元素 **0 误差**。
- **图捕获的根因是"捕获期不能分配"**（连 `torch.empty(4)` 都失败）；**零分配捕获可用**（48 层小算子链 4.36 → 1.50 ms，2.90×）。

## 关键数字（decode 分解，170 ms/步）

| 段 | 耗时 | 访存下限 | 差距 |
|---|---:|---:|---:|
| MoE | 79 ms | ~19 µs/层 | ~86× |
| QSA | 50 ms | ~3.2 µs/层 | ~1300× |
| GDN | 19 ms | — | — |
| prep | 26 ms | — | — |

## 下一步

全 FP8 计算链路已落地 MoE（§18）：存储保持 4-bit，计算前 LUT 动态展开成 fp8，
`bmm(out=bf16)` 走厂商 fp8 张量核（365 TFLOPS vs bf16 173）⇒ MoE 55 → 27.7 ms/层，prefill 1,732 → 1,983。
下一步：稠密层与 lm_head 也走 fp8，然后 fp8 KV，最后攻内核效率与零分配图捕获。
