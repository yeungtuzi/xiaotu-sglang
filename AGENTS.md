# 0. ⭐ 通用纪律在 workspace 级

- QA 错题本：`/root/lvllm/USER_QA_LEDGER.md`（原 xiaotu-llm 台账已迁入，append-only）
- 铁律：`/root/lvllm/IRON_RULES.md`（含 W1 CED 20 层口径 / W2 重启纪律 / W3 禁 coredump / W4 MUSA 平台 / W5 记录纪律）
- ⛔ 不许在项目里另建 QA 账本或铁律副本；项目 AGENTS.md 只写项目特有内容。


## 0. ⛔ 铁律：ds41f 是 causal encoder-decoder，**prefill 只用前 20 层**

> 用户 2026-11-27 明确纠正（并被反复遗忘，禁止再犯）。

- ds41f 的 prompt 处理（prefill）**只走前 20 层**；后 20 层只在 decode 阶段参与。
- ⇒ 所有 prefill 的算账、瓶颈分析、优化目标**一律按 20 层口径**：
  - H2D 只需 `20 × 6.9 GB = 138 GB`（不是 276 GB）；
  - 计算量只有 20 层（不是 40 层）；
  - 每层允许耗时 = `8.192 s / 20 = 410 ms`（1000 tok/s）、`4.1 s / 20 = 205 ms`（2000 tok/s）。
- 看到「40 层」的算账出现在 prefill 语境里 ⇒ 直接判定为错误，重算。


## 0.2 上游移植纪律（2026-11-27 用户定）

1. 本机是 **MUSA GPU**（torch_musa，Triton-MUSA）：**GPU 加速，但不是 CUDA、也不是 CPU**。
   - 移植上游代码时必须逐个检查：`is_cuda()` / `torch.cuda.*` / `cudaStream*` / sm90+ 专用 kernel /
     `flashinfer`、`cutlass`、`deep_gemm` 等 CUDA-only 依赖；
   - 正确做法：走 Triton-MUSA 或 `torch.musa` 等价实现，**绝不**退化成 CPU 路径（那会慢 1-2 个数量级）；
   - 平台判定要用 `get_platform()`，不要用 `torch.version.cuda` 之类。
2. 任何“上游已经支持/已经优化”的结论，必须给出**上游出处**（PR / release / commit），并核对
   **本 fork 的基线版本是否包含它**；不包含就自己补，不要把上游 shi p 的行为当成既有事实。
3. ds41f 的上游事实（2026-11-27 核对）：
   - SGLang **Day-0 支持 DeepSeek-V4.1**（2026-09-08），集成 PR #38798，正式随 **v0.5.21**（2026-10-02）发布；
   - V4.1 的代码位于 `srt/models/deepseek_v4.py` + `deepseek_v4_dspark.py`；
   - **v0.5.23**（2026-11-01）才加入「decoder replay tail layers 走 CUDA 图」，8K prefill +33%（GB300 TP4）。
     ⚠️ **不要以为 MUSA 拿不到图**：本项目（qfn 阶段）已经在 MUSA 上实现了**零分配图捕获**——
     `patches/musa_graph_arena.py`（1063 行，arena 分配器）+ `patches/musa_graph_alloc/`（arena_alloc.c /
     install_arena_alloc.py / sitecustomize.py）+ `probe/gcap_poc.py`（48 层小算子链 4.36→1.50 ms，2.90×），
     且 qfn 生产用 `--cuda-graph-backend-decode full` 跑通、并修好了「捕获期流必须解析」的问  题。
     ⇒ ds41f 的 prefill（含 CED tail replay）同样**应该走图捕获**，只是需要用 arena 分配器 +
     捕获期流解析那套已经验证过的做法，而不是以「MUSA 无图」为由放弃。
4. 模型卡事实：`model_type=deepseek_v41`、`architectures=[DeepseekV41ForCausalLM]`、
   `text_config.model_type=deepseek_v41_text`，含 `kv_source_layer_ids/index_source_layer_ids/
   candidate_source_layer_id/engram_layer_ids/dspark_target_layer_ids`。

## 0.0 纠错台账（必读）

用户纠正过的条目统一记在**workspace 级台账**：`/root/lvllm/USER_QA_LEDGER.md`（原 xiaotu-llm 台账已迁入，append-only）
（格式 `## #NNN 用户<动作>：<主题>（日期）` + 用户原话/我当时在做什么/这句话改变了什么/我当时错在哪/证据/泛化判据）。
铁律见 `/root/lvllm/IRON_RULES.md`（W1–W5）。
⛔ **不许在本仓库另建 QA 账本**（2026-11-27 已被用户纠正一次）。动手前先读该台账最近条目。


## 0.3 执行自检（2026-11-27 用户点名：写了却没执行）

动手前必须过三问（细则见 `/root/lvllm/IRON_RULES.md` **W6**）：
1. 要杀/重启的**具体对象**与 PID 核对了吗？（禁止 `pkill -f`）
2. 这条命令会超过 **90 s** 吗？（超了拆成 `docker exec -d` + ≤60 s 短轮询）
3. 我引用的事实（层数/口径/上游行为）**出处**写进回复了吗？

## 0.1 当前目标（2026-11-29 更新）

**prefill 线已结案**：ds41f 单卡 TP=1、`T=8192` 从修完数值正确性的真实基线 `908.5` 提到
**`1682 tok/s`**（峰值 `1739`；工程推荐 `RESIDENT_LAYERS=2` + `MEMFRAC=0.28`，仍留 ~29 GiB 给 decode）。
未到 2000 达标线，但收益显著（+85%），用户已确认收口 —— 见 `dev-docs/DS41F_PREFILL_RESULT_V2.md`。

**下一目标：decode**（用户 2026-11-29 Turn 54 定）。开工前先确认口径（qfn 还是 ds41f、
单流还是并发、目标 tok/s），并注意 ds41f 的 `/generate` 带 `max_new_tokens>=1` 有把服务搞
wedge 的已知风险（`MUSA_PERF_PITFALLS.md` §20），须先正面解决。

# AGENTS.md —— xiaotu-sglang

> **定位（2026-11-29 更新）**：本项目是基于 **sglang-musa** 的 SGLang 引擎 fork，
> 同时支持 **CUDA / MUSA** 后端、**GPU 全驻留与 GPU+CPU 混合**两种权重装载方式，
> 并针对 **MTT S5000** 做 prefill / decode 优化；混合推理与显存管理思路参考同工作区
> `repos/xiaotu-llm`（公开仓库 `Xiaotu-LLM`）。
>
> - `qfn-mxfp4` 线（最初目标）：服务 `Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，
>   **权重全驻留 GPU、全部计算在 GPU 上**，TP=2。
> - `ds41f` 线（2026-11-26 起）：服务 `DeepSeek-V4.1-Flash`，CED 20 层 prefill + decode，单卡 TP=1。
>
> ⇒ `xiaotu-llm` 的"禁止显存常驻""不许阻塞前台"等条款**不是本项目的强制章程**，
> 但其混合推理/显存管理经验可以作为参考。

## 1. 项目定义（2026-11-18 起，数据更新至 2026-11-29）

**目标**：在 MUSA S5000 `worker32093` 上，用 **SGLang** 引擎、**TP=2** 运行
`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（简称 qfn-mxfp4），达成：

| 指标 | 目标 | 当前最好（实测） |
|---|---:|---:|
| prefill | **> 4,000 tok/s** | **3,731.8 tok/s**（16K 载荷，干净 MUSA 5.2 栈）|
| decode 单流 | **> 500 tok/s** | **31.0 tok/s**（MTP 开；非 MTP 18.5）|
| decode 并发 | **> 500 tok/s** | **695.6 tok/s**（bs=192，非 MTP，纯解码边际法）|

> 与 `README.md` 的「目标与现状」表保持同源（2026-11-29 核对）。单流 decode 仍是最大缺口。

**口径**：`docs/BENCH_PROTOCOL.md` §2 —— 15K 载荷 + `max_tokens=min_tokens=N` + `ignore_eos=true` + salt + warmup，N=1024（或 256），n ≥ 4×并发。

## 2. 环境（硬事实，勿再"重新发现"）

| 项 | 值 |
|---|---|
| 跳板 | `10.121.61.10` → TUI `"1"+Enter`×3 → `worker32093`(10.121.32.93)，用户 `mccuseradmin` |
| 持久 SSH | `tmp/s5000-access/bssh_send.py`（客户端）/ `bssh_daemon.py`（daemon）|
| 容器 | `sgltest`；python `/root/.virtualenvs/sglang-default/bin/python`（3.10.12, torch 2.9.0 MUSA）|
| sglang fork | `/home/mccuseradmin/s5000/sglang-qsa/python/sglang`（**非 git 仓库**，改动靠 `.bak_*` 备份）|
| 依赖 overlay | `/home/mccuseradmin/s5000/sgl_deps`；`PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python` |
| 设备 | `MUSA_VISIBLE_DEVICES=1,2`（**GPU0 有别的 agent 在用，禁止碰**）|
| 模型 | `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（117 GB，MXFP4 专家 + FP8 其余）|
| 服务端口 | 31000（`curl 127.0.0.1:31000/health`）|
| 启动脚本 | `scripts/launch_nocache.sh`（稳定配置）、`launch_fm2.sh`（fast MoE + 探针）|
| 服务启动耗时 | ≈4–5 分钟 |

## 3. 硬件能力（**已实测/已反汇编验证**，禁止再凭直觉否定）

| 项 | 实测值 | 依据 |
|---|---:|---|
| FP8 峰值 | 1000 TFLOPS（厂商标称） | 厂商规格 |
| 厂商 fp8 GEMM 4096³ | **703 TFLOPS**（峰值 70%） | `probe/fp8_orient.py` |
| 厂商 bf16 GEMM | 374–397 TFLOPS | 同上 |
| bf16 GEMV 有效带宽 | 1,278–1,297 GB/s（满带宽） | `probe/fp8_bw.py` |
| Triton `tl.dot` fp8 / bf16 | 74 / 90–95 TFLOPS，**都发 SQMMA** | `probe/tdot_sweep.py`、`probe/asm_probe.py` |
| Triton fp8 + `num_stages≥3` | **非法访存崩溃**（后端 bug） | 同上 |
| libdevice | 存在：`/usr/local/musa/mtgpu/bitcode/libdevice.31.bc`（默认加载） | `MUSAOptions.extern_libs` |
| 捕获期分配 | **不支持**（连 `torch.empty(4)` 都失败） | 报告 §14 |
| 零分配图捕获 | **可用**：48 层小算子链 4.36 → 1.50 ms（2.90×） | `probe/gcap_poc.py` |
| MXFP4→FP8 LUT 展开 | **0 误差**（6,553,600 元素） | `probe/fp8_expand.py` |

## 4. 方法纪律（2026-11-18 用户明确要求，源于一次真实翻车）

1. ⛔ **禁止**在未查上游文档 / 未读本地源码 / 未反汇编 / 未标定带宽峰值前，断言"本机缺某能力"。
2. 任何"慢 N 倍"的结论必须同时给：**实测值、理论下限（带宽或峰值）、达成率**。
3. 自己写的低效实现**不能**作为硬件能力的证据（会形成自证循环）。
4. 结论必须标注来源：`实测` / `源码` / `反汇编` / `厂商标称` / `推断`；**推断不得单独作为结论**。

> 反面案例（详见 `dev-docs/REPORT_*.md` §17）：曾断言"缺 libdevice""fp8 dot 不走张量核""厂商无高效 GEMV"，
> 全部被反汇编/标定推翻；更糟的是据错误假设写了低效实现，又用其数字"证明"硬件弱。

## 5. 运维纪律

1. **只碰 GPU1/GPU2**；GPU0 属于其他 agent。
2. 杀 sglang 进程时：只在容器内、按**已核对的 PID** 杀；⛔ 禁止 `pkill -f`（历史两次误杀自己的 shell）。
3. SSH daemon 单会话：**远端命令保持在 90 秒内**，长任务用 `docker exec -d` 后台跑 + 短查询。
   会话卡死时用 `pgrep -x python3 -a | grep -F bssh_daemo` 找 PID（**不要用 `pgrep -f`**，会匹配到自己）后重启 daemon。
4. 每次改动都要有 `.bak_*` 备份；源码目录不是 git 仓库。

## 6. 目录结构

```
AGENTS.md                本文件
README.md                项目简介与结果速览
dev-docs/                报告（append-only）、协议引用、状态台账
  MUSA_PERF_PITFALLS.md  ⭐ MUSA/torch_musa/Triton-MUSA 的坑清单（实测+判据+正确写法）
                         ——发现"厂家算子/torch 实现不对劲"时先查它，并把新发现补进去
  REPORT_QWEN38_SGLANG_MUSA_2026-11-17.md
probe/                   独立探针脚本（fp8 展开/带宽标定/图捕获/MoE 原型…）
patches/                 对 sglang fork 的 unified diff + 新文件全文
scripts/                 启动脚本、基准脚本、质量检查
notes/                   零散记录
```

## 7. 当前状态（2026-11-29 更新）

**两条模型线的现状**

| 线 | prefill | decode |
|---|---|---|
| `qfn-mxfp4`（TP=2，全驻留 GPU） | **3,731.8 tok/s**（16K 载荷，目标 4,000，达成 93%） | 单流 **31.0**（MTP）/ 18.5（非 MTP）；并发 **695.6**（bs=192） |
| `ds41f`（TP=1，单卡） | **1,682 tok/s**（`T=8192` 冷 prefill，真实基线 908.5 → +85%；峰值 1,739） | 尚未测（下一步） |

- **已达成**（11-18 起累计）：QSA prefill MUSA 化（190→66 ms/层）、QSA 空批次崩溃修复、
  容量断言改 readback、MUSA **零分配图捕获** PoC（48 层算子链 2.90×）、MXFP4→FP8 无损 LUT 展开、
  FP8/bf16 GEMM 与 bf16 GEMV 带宽标定；ds41f 侧 8 个静默正确性/IMA bug 根治（`MUSA_PERF_PITFALLS` §26–§28）。
- **最大缺口**：decode 单流（qfn 31.0 vs 目标 500）；ds41f decode 尚无基线数据。
- **进行中/下一步**：**decode**（用户 11-29 指定）。开工前先确认口径（qfn 还是 ds41f、单流还是并发、
  目标 tok/s），并先解决 ds41f `/generate` 带 `max_new_tokens>=1` 的 wedge 风险（`MUSA_PERF_PITFALLS` §20）。
