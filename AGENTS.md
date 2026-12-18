# 0. ⭐ 通用纪律在 workspace 级

- QA 错题本：`/root/lvllm/USER_QA_LEDGER.md`（原 xiaotu-llm 台账已迁入，append-only）
- 铁律：`/root/lvllm/IRON_RULES.md`（含 W1 CED 20 层口径 / W2 重启纪律 / W3 禁 coredump / W4 MUSA 平台 / W5 记录纪律）
- ⛔ 不许在项目里另建 QA 账本或铁律副本；项目 AGENTS.md 只写项目特有内容。


## 0.-1 ⛔ 第 1 条：禁止「改一点 → 重启服务 → 看日志」式调参开发（2026-11-30 用户定）

> 由来：DSPARK 调试中一度靠「加一条 print → 重启实例 → 看日志」推进，单次启停 12–15 分钟
> （模型加载 + 图捕获），一晚只能试两三个假设。真正修掉 verify 行数缺陷（`Expected 6, got 1`）
> 靠的是读完 `_output_rows / _slice_output / _alloc_full_buffer` 三处代码 + 离线单测，
> 而不是再启一次服务。

1. **重启只当里程碑验证**：单次启停 ≥15 分钟的实例（ds41f 生产 `31010`、spec `31011`）
   **只允许**在「改动已自审 + 离线验证通过 + 预期结果写成可观测判据」之后使用，
   不得用于试探性观察。
2. **禁止调参式开发**：不允许「改一行 → 重启 → 看有没有变好」。一轮改动必须能写成
   **现象 → 代码依据（`文件:行`）→ 根因 → 修法 → 预期日志/数值** 五段，否则不许重启。
3. **代码先自审再上机**：
   - 读完整调用链（谁产生、谁截断、谁消费），不要只盯报错那一行；
   - 改共享基础设施（如 `breakable_cuda_graph_backend`）必须先写离线单测（CPU 张量 + stub 即可）
     并 `py_compile` 全通过；
   - 幂等补丁脚本必须 `--check` 全 `[skip]`，锚点（`old`）唯一，且**禁止**在未确认
     `--check` 的情况下直接跑应用模式（会二次包装/重复插入）。
4. **多查资料**：先核对上游契约（例：spec 图输出行数由 `cuda_graph_output_rows` 定义、
   `graph key` 是请求数而非 token 数），不造与上游契约冲突的补丁；有上游 PR/文档就引用出处。
5. **算法改动先过 micro bench / 单元测试**：任何算法或数值路径的改动（GEMV/MoE/attention 变体、
   spec 采样与接受逻辑、调度策略等），必须先有 **micro bench 或单元测试** 给出达标数字
   （对比基线、误差与耗时都要有），**达标后**才允许合入主代码、进入「等里程碑测试」的状态；
   未达标的改动只留在 `probe/` 或分支里，不进主线、不占据生产实例。
6. **一次只改一个可失败因素**，并写明回滚路径（`.bak_*` / tag / commit id）。

判据（自检）：
- 重启前拿不出「离线验证证据 + 预期数值」⇒ 违规；
- 在无单测覆盖的共享路径上直接上机 ⇒ 违规；
- 「再启一次看看」出现两次而根因仍未定位 ⇒ 违规。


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

## 0.0.1 decode 机制验证顺序（2026-11-30 用户定，禁止跳步）

热专家不是"一个开关"，而是三步机制，每步独立判据（台账 #458）：

1. **GPU decode 速度非常高**：用 1–2 层常驻权重做 microbench（**不加载真实 KV、不起全量服务**），
   GPU 侧 per-layer × 40 层必须远快于 CPU 基线（25 tok/s ⇒ 40 ms/步）；
2. **命中热专家时速度接近第 1 步**：只走命中路径，确认命中不引入额外固定延迟；
3. **未命中专家由 CPU 算，且不搬专家**：只搬 10 KB 级激活；CPU 成本随命中率线性下降。

若机制没生效，按固定归因树排查，**不许先调参数**：
① GPU 计算有问题 ② CPU 读取显存中的 KV 有问题 ③ 链条中存在固定延迟。

速度若没到"几百 tok/s"量级，必须给出 GPU 占用分析（bf16/fp8 计算利用率、空转时间、显存占用）。


## 0.0.2 micro bench 执行纪律（2026-12-01 用户定）

1. **必须有墙钟预算**：任何 bench 的计时循环用「跑够 X 秒或 N 次，取先到者」，
   禁止用固定大迭代数让命令长时间挂住；超时立即中断并先修错。
2. **计时前先验「真的写入了」**：同一内核用两组不同输入各跑一次，输出必须逐元素都变；
   有不变化的行说明内核 fault 了（MUSA 设备侧断言只留一行 warning，输出是旧内存），
   这种内核的任何速度数字都无效。
3. **设备张量必须在计时循环外**：`x.to(dev)` / `w.to(dev)` 放进 lambda 会把 H2D 算进耗时
   （实测把 52 µs 的 GEMV 记成 5 ms）。
4. **数值先过再计时**：先做最小形状（单 K 块/单 tile）对拍，过了再测全量。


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

**口径**：`dev-docs/BENCH_PROTOCOL.md` §2/§6 —— 15K 载荷 + `max_tokens=min_tokens=N` + `ignore_eos=true` + salt + warmup，N=1024（或 256），n ≥ 4×并发。

## 2. 环境（硬事实，勿再"重新发现"）

> 两条模型线跑在**不同的容器与软件栈**上，**不要混用**。共同点：同一台开发机 `worker32093`
> （`10.121.32.93`，用户 `mccuseradmin`）；**只碰 GPU1/GPU2，严禁碰 GPU0**。

### 2.1 `qfn-mxfp4` 线（TP=2，全驻留 GPU）

| 项 | 值 |
|---|---|
| 容器 / 端口 | `sgltest` / 31000（`curl 127.0.0.1:31000/health`）|
| python | `/root/.virtualenvs/sglang-default/bin/python`（3.10.12，torch 2.9.0 MUSA）|
| sglang fork | `/home/mccuseradmin/s5000/sglang-qsa/python/sglang`（**非 git 仓库**，改动靠 `.bak_*` 备份）|
| 依赖 overlay | `/home/mccuseradmin/s5000/sgl_deps`；`PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python` |
| 模型 | `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（117 GB，MXFP4 专家 + FP8 其余）|
| 设备 | `MUSA_VISIBLE_DEVICES=1,2` |
| 启动 | `scripts/launch_nocache.sh`（稳定）、`launch_fm2.sh`（fast MoE + 探针）；≈4–5 分钟到 ready |

### 2.2 `ds41f` 线（TP=1，单卡）

| 项 | 值 |
|---|---|
| 容器 / 端口 | `sgl52run` / 31010 |
| 软件栈 | 镜像 `xiaotu/sglang-musa52:v1`：torch **2.11.0.post2+musa5.2.0** + torch_musa 2.11；`python3.10`，`PYTHONPATH=/opt/py52` |
| ⚠️ torch 版本 | **必须用镜像自带 torch 2.11**；PyPI 的 torch 2.11 不能用（`libtorch_python.so` 不再导出 `handle_torch_function`，torch_musa 缺符号）|
| 模型 | `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（475.1 GiB）|
| 设备 | **只用 GPU1**（单卡 TP=1）|
| 启动 | `docker exec -d sgl52run env CED_REPLAY=1 TAG=... PINW=600 MEMFRAC=0.28 bash /h/launch_pf1.sh`；`ready to roll` 后还要数分钟才 `health=200` |
| 热配置 | `/h/probe/xts_env`（每次调用重读，改完无需重启）、`/h/probe/mla_tune`（生产 = `4 2 0 0 1 0 64 64 8`）|

### 2.3 访问方式（2026-11-29 起）

- 远端命令：`ssh musa '<cmd>'`，或 `python3 tools/rc.py --host '<cmd>'`（宿主）/ `python3 tools/rc.py '<cmd>'`（默认进容器）。
  **已改为直连开发机，不经堡垒机**（`RC_DIRECT=0` 可回退旧的 daemon 路径；那条路已不可靠）。
- VPN `tun0` 断开时：`Xvfb :99` + `HillstoneSecureConnect` + `xdotool mousemove 266 257 click 1`，
  出现 `200.125.x.x` 即恢复（详见 `MUSA_PERF_PITFALLS.md` §24；需要 `danger-full-access` 文件策略，否则 Xvfb 写不了 `/var/lib/xkb`）。
- 单条远端命令控制在 **90 s 内**；长任务用 `docker exec -d` 后台跑 + 短轮询。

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
3. 远端：直连 `ssh musa`（`ControlMaster 1h`）或 `tools/rc.py`；**单条命令保持在 90 秒内**，
   长任务用 `docker exec -d` 后台跑 + 短轮询。连接卡死时先看是否被自己的 `ssh` 会话占住
   （`ps -eo pid,args | grep -F 'ssh musa'`），**不要用 `pgrep -f`**（会匹配到自己）。
4. 每次改动都要有 `.bak_*` 备份；源码目录不是 git 仓库。

## 6. 目录结构

```
AGENTS.md                本文件
README.md                项目简介与结果速览
dev-docs/                报告（append-only）、协议引用、状态台账
  HARDWARE_TUNING_GUIDE.md ⭐ 混合推理硬件特化参数与换机重标定手册（线程/NUMA/自旋/显存/拓扑/XTUP）
  A100_DEPLOY_AND_PERF_REPORT.md  A100 SM80 + EPYC 9654 部署与实测报告
  MUSA_PERF_PITFALLS.md  ⭐ MUSA/torch_musa/Triton-MUSA 的坑清单（实测+判据+正确写法）
                         ——发现"厂家算子/torch 实现不对劲"时先查它，并把新发现补进去
  REPORT_QWEN38_SGLANG_MUSA_2026-11-17.md
a100/                    CUDA SM80 (A100) 混合推理优化栈与运维脚本（launch_a100_ds41f.sh 等）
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
| `ds41f`（TP=1，单卡） | **1,682 tok/s**（`T=8192` 冷 prefill，真实基线 908.5 → +85%；峰值 1,739） | 基线 `dec10`：`bs=4` **46.26 tok/s**、`bs=1` **56.5 ms/step**（KV 3.15M tokens）；DSPARK 探测受阻，见 `dev-docs/DECODE_DSPARK_MUSA_FINDINGS.md` |

- **已达成**（11-18 起累计）：QSA prefill MUSA 化（190→66 ms/层）、QSA 空批次崩溃修复、
  容量断言改 readback、MUSA **零分配图捕获** PoC（48 层算子链 2.90×）、MXFP4→FP8 无损 LUT 展开、
  FP8/bf16 GEMM 与 bf16 GEMV 带宽标定；ds41f 侧 8 个静默正确性/IMA bug 根治（`MUSA_PERF_PITFALLS` §26–§28）。
- **最大缺口**：decode 单流（qfn 31.0 vs 目标 500）；ds41f decode 尚无基线数据。
- **进行中/下一步**：**decode**（用户 11-29 指定）。开工前先确认口径（qfn 还是 ds41f、单流还是并发、
  目标 tok/s），并先解决 ds41f `/generate` 带 `max_new_tokens>=1` 的 wedge 风险（`MUSA_PERF_PITFALLS` §20）。

---

## 8. 硬件特化参数与换机重标定清单（CUDA A100/EPYC 混合栈 · Agent 必读）

> ⚠️ **强约束**：`a100/` 下的默认值（见 [`a100/launch_a100_ds41f.sh`](a100/launch_a100_ds41f.sh)、[`a100/patch_xiaotu_moe_zen4.py`](a100/patch_xiaotu_moe_zen4.py)、[`a100/build_xiaotu_moe_zen4.sh`](a100/build_xiaotu_moe_zen4.sh)、[`a100/ds41f_a100_adaptive_dspark.json`](a100/ds41f_a100_adaptive_dspark.json)）均为**当前基准硬件（`2× A100-PCIE-40GB PCIe SYS` + `2× EPYC 9654 192C NPS4` + `RAID5 NVMe` + `DeepSeek-V4.1-Flash-1214`）深度特化**的结果。
> **任何时候只要更换 GPU、CPU、显存容量、NUMA/NPS 模式、卡间互联、磁盘或模型 Checkpoint**，启动或优化前**必须先重查拓扑并按 [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md) 逐项重标定**，严禁原封不动直接套用并靠重启试错。

| 关键参数 / 文件 | 当前特化值 | 绑定的硬件 / 模型特征 | 换机 / 换权重必须检查与调整的点 |
|---|---|---|---|
| `XIAOTU_MOE_THREADS` | `95` | `96 核/socket`（EPYC 9654 `NPS4`，TP=2 独享 1 socket）扣 1 个 `h2d_core` | 按 `每 rank 独占物理核数 - 1` 设上限，扫描 `75%~100%` 防止线程超订 |
| `target_node` (`a100/patch_xiaotu_moe_zen4.py`) | `(world_ > 1) ? ((rank_ % 2) * 4) : -1` | **硬编码假设 8 节点 NPS4 且 GPU1→Node0、GPU2→Node4** | 换机务必先看 `nvidia-smi topo -m` 与 `/sys/bus/pci/devices/*/numa_node` 更新绑定节点 |
| `XIAOTU_MOE_SPIN_IDLE_US` | `2000` µs | 本机层间 GPU+A2R+Engram 空窗 `~0.5–1.5 ms`（旧 `500` 会每层 futex 唤醒拖慢 `9–25 ms`） | 设为新机最大层间间隙的 `1.5×–3×`，并用带 `gap_us` 离线微基准 + 停流空载 `< 2%` CPU 验证 |
| `XIAOTU_MOE_SHARD_HUGEPAGE` | `0` | EPYC 9654 在 `T=3` 下开大页实测反慢 `+2.4 ms/step` | 严禁拍脑袋设 `0` 或 `1`：换 CPU/内核必须对 `0/1` 做 `T=3/6/12` 离线 A/B 实测 |
| `-march` / SM 编译标志 (`build_xiaotu_moe_zen4.sh`) | GCC 16 `-march=znver4` + `sm_80` + AVX-512BF16/VNNI | AMD Zen4 + A100 SM80 | 换 Zen5/Intel AMX/新代 GPU 必须改 `-march` 与 `--gencode=sm_XX` 并重编 |
| `XTS_MEM_FRAC` / `XTS_KV_TARGET_TOKENS` | `0.83` / `1048576` | 单卡 `40 GB` 预算下挤 `46 槽/层` 热池 + 保 ~1M KV + 18K Prefill 余量 `~4.49→0.84 GB` | 换 `24/72/80/96/141 GB` 显存卡必须按显存恒等式重算并做最大 chunk Prefill 压测 |
| `XTS_HOT_SEED_TABLE` / `XTUP v2` | 自动优选 `pin_1214` (`ver=2`) + 注水分配 | 强绑定具体权重版本（`1017` 在 `1214` 仅 `22.6%`，重采 `1214` 注水达 **`60.81%`**） | 换模型 Checkpoint 或业务域后须开启 `XTS_HOT_DUMP_SEED_PATH` 重采 `> 100K` 样本再生 |
| `--tp-size 2` + `--disable-custom-all-reduce` | `TP=2`，禁 Custom AR（不用 EP/DP） | `2×40 GB` + PCIe `SYS` 无 P2P；`K=6` 下 `EP=2` 不省通信且增 `31%` 倾斜 | 若换 **≥72–80 GB 单卡**，优先切 `TP=1` 省 ~10–14 ms A2R；若有 **NVLink**，去掉禁用 Custom AR |
| `a100/ds41f_a100_adaptive_dspark.json` | `bs 1–2→6`, `3–7→4`, `≥8→1 bypass` | 本机 CPU MoE 斜率 vs Draft 延迟 | 换硬件后用 `a100/sps_profile_a100.py` 重采各 batch 步时标定断点 |
| `XTS_ENGRAM_FAST_LOAD_THREADS` & `drop-cache` | `4`（`O_DIRECT`）+ 默认释放页缓存 | RAID5 NVMe 并发度 + 475 GiB 模型防挤爆 Node 0/4 | 换高速 PCIe 5.0 NVMe RAID 可压测调大；若容器挂载不支持 `O_DIRECT` 可降回 `0` |

> **标准换机顺序**：`硬件/NUMA/PCIe 拓扑探测 → 重编 C++/CUDA → 离线带间隙 CPU 微基准定 THREADS/SPIN_IDLE_US/HUGEPAGE → 重算 TP 拓扑与显存配额 → 采样 XTUP v2 注水表 → 校准 DSpark 阈值`。详细公式、依据与已证伪反模式见 [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md) 与 [`dev-docs/A100_DEPLOY_AND_PERF_REPORT.md`](dev-docs/A100_DEPLOY_AND_PERF_REPORT.md)。
