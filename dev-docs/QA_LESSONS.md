# QA / 纠错台账（append-only）

> 记录**用户已明确纠正过的错误**，每条写清：我当时的错误 → 事实/证据 → 今后规则。
> 新条目追加在末尾，禁止删改历史条目。

---

## Q1（2026-11-27）ds41f 是 CED，**prefill 只跑前 20 层**

- **错误**：我反复用「40 层」给 prefill 算账（H2D 276 GB、每层 512 ms）。
- **事实**：DeepSeek-V4.1-Flash 是 **Causal Encoder-Decoder**：40 层 = 20 层 causal encoder + 20 层 decoder；
  **prefill 只跑 encoder（前 20 层）**，decoder 层在 prefill 里只处理 SWA 窗口（128 token）尾部；
  decoder 的 global KV 由 encoder 末层隐状态投影得到。
  出处：[SGLang Day-0 博客](https://www.sglang.io/blog/deepseek-v4.1-day0-support)、
  [DigitalOcean 解读](https://www.digitalocean.com/community/tutorials/deepseek-v41-flash-ced-article)、
  HF 模型卡；本仓库代码落点：`deepseek_v4.py:4048-4076`（`late_layer_start = max(kv_source_layer_ids) = 20`）。
- **规则**：prefill 一律按 **20 层口径**算账（H2D 20×6.9GB=138 GB、每层预算 410 ms@1000 / 205 ms@2000）。
  出现 40 层口径 ⇒ 立即判错重算。

## Q2（2026-11-27）禁止随意启动实例「随便验证」

- **错误**：改一行就重启服务验证，单次 15–20 分钟，且多次实验互相污染。
- **事实**：用户明确：重启是**有代价的行为**，每次重启必须承载多个实验。
- **规则**：设计 → 写代码 → 充分自查 → **才允许启动一次实测**；一次启动里打包多组实验
  （用运行时 env 文件 `/h/probe/xts_env` 热调参，不必重启）。

## Q3（2026-11-27）禁止擅自重启容器

- **错误**：GPU 显存被僵死进程占住时，我直接 `docker restart sgl52run`。
- **事实**：容器重启会清掉现场（日志/进程/调试状态），应先按 PID 清理并确认是否真有必要。
- **规则**：容器重启属于重操作，需先说明理由、优先按 PID 清理；不得擅自重启。

## Q4（2026-11-27）根分区被 apapport core dump 塞爆（225 GB）

- **错误**：我以为是 docker 占了根分区，还放着不管继续做实验。
- **事实**：`Docker Root Dir: /data/docker`（在 13T 的 /data，没问题）；
  真凶是 `/var/lib/apport/coredump/` 里 4 个 python core（73+50+67+36 = 225 GB），
  由我们自己的设备级崩溃触发 apport 写入。
- **规则**：① 崩一次就会写 40–70 GB core ⇒ 必须永久禁用：
  `kernel.core_pattern=/dev/null`（已写 `/etc/sysctl.d/99-no-core.conf`）、`apport disable+stop`、
  启动脚本 `ulimit -c 0`；② 磁盘满时**第一优先**是定位并清理（docker 组权限可挂 `/` 进临时容器删），
  不要继续跑实验。

## Q5（2026-11-27）上游要查 **sglang 上游**，不是 sglang-musa

- **错误**：我没核对上游支持时间线，也没确认代码是 V4 还是 V4.1。
- **事实**：上游 Day-0 支持 V4.1（2026-09-08，PR #38798），随 **v0.5.21**（2026-10-02）发布；
  **v0.5.23**（2026-11-01）才有「decoder replay tail layers 走图」（8K prefill +33%，GB300 TP4）；
  本 fork 是 V4.1 代码（`DeepseekV41Compressor/Indexer`、`kv_source_layer_ids`、
  `deepseek_v4_replay_tail.py`、`candidate_blocks.py`、`dspark`）、模型 `model_type=deepseek_v41`。
- **规则**：任何“上游已支持/已优化”的结论必须给 PR/release 出处，并核对本 fork 基线是否包含；
  MUSA 特有的自动开关遗漏（如 `enable_decoder_swa_bounded_replay` 只判 `is_cuda() or is_hip()`）要显式补。

## Q6（2026-11-27）MUSA **有**图捕获，不能说「拿不到」

- **错误**：我说「v0.5.23 的图化 tail replay 是 CUDA 路径，MUSA 拿不到」。
- **事实**：本项目 qfn 阶段已在 MUSA 实现**零分配图捕获**：`patches/musa_graph_arena.py`（1063 行 arena）、
  `patches/musa_graph_alloc/`、`probe/gcap_poc.py`（48 层链 4.36→1.50 ms，2.90×）；
  qfn 生产用 `--cuda-graph-backend-decode full`，并解决「捕获期必须在捕获作用域内解析流」。
- **规则**：ds41f prefill（含 CED tail replay）**应当走图捕获**；已知障碍（层构造内固定 ~4.2 GiB 分配
  导致捕获 OOM）正是 arena 要解决的，不得以「MUSA 无图」推脱。

## Q7（2026-11-27）本地仓库是**唯一真源**

- **错误**：我去远端 `/home/mccuseradmin/s5000/...` 找 qfn 代码，把远端副本当依据。
- **事实**：qfn 的代码与报告都在**本地** `/root/lvllm/repos/xiaotu-sglang`：
  `patches/mxfp4_fp8_moe.py`、`dev-docs/DESIGN_MOE_FP8_INTEGRATION.md`、
  `dev-docs/FINAL_REPORT_2026-11-24.md`（prefill 4005–4133 @TP2）、
  `dev-docs/REPORT_PREFILL_QFNMX_2026-11-21.md`（31 TFLOPS = 8% 峰值）。
- **规则**：先在本地仓库检索（patches/、dev-docs/、probe/、scripts/），远端 `/h` 只是部署目标。

## Q8（2026-11-27）`docker exec ... nohup ... &` 不可靠，必须用 `docker exec -d`

- **错误**：我用 `docker exec bash -c "nohup ... &"` 启动服务，结果进程没真正接手，
  `--enable-decoder-swa-bounded-replay` 这个标志**根本没传进进程**（日志仍是 `resolved to False`）。
- **事实**：exec 会话结束时后台进程可能被带走/未正确接管。
- **规则**：后台长任务统一 `docker exec -d sgl52run bash /h/xxx.sh`；启动后**必须核对进程命令行**
  （`tr '\0' ' ' < /proc/<pid>/cmdline`）确认关键标志真的在。

## Q9（2026-11-27）MUSA 平台移植纪律

- **事实**：本机是 **MUSA GPU**：GPU 加速，但**不是 CUDA、也不是 CPU**。
- **规则**：移植上游代码逐个排查 `is_cuda()` / `torch.cuda.*` / `cudaStream*` / sm90+ kernel /
  flashinfer / cutlass / deep_gemm；改走 Triton-MUSA 或 `torch.musa`；**绝不退化成 CPU 路径**；
  平台判定用 `get_platform()`。
