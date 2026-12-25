# 0. ⭐ 通用纪律在 workspace 级

- QA 错题本：`/root/lvllm/USER_QA_LEDGER.md`（原 xiaotu-llm 台账已迁入，append-only）
- 铁律：`/root/lvllm/IRON_RULES.md`（含 W1 CED 20 层口径 / W2 重启纪律 / W3 禁 coredump / W4 MUSA 平台 / W5 记录纪律 / W6 执行自检）
- ⛔ 不许在项目里另建 QA 账本或铁律副本；项目 AGENTS.md 只写项目特有内容。
- 后端特有规则已按方案 B 单仓解耦拆分：
  - **NVIDIA CUDA 后端（A100 SM80 / SM120 / Thor SM110）**：[`cuda/AGENTS.md`](cuda/AGENTS.md)
  - **摩尔线程 MUSA 后端（MTT S5000 MP31 / M1000 MP22）**：[`musa/AGENTS.md`](musa/AGENTS.md)
  - **跨后端共享补丁与网关**：[`common/README.md`](common/README.md)


## 0.-1 ⛔ 第 1 条：禁止「改一点 → 重启服务 → 看日志」式调参开发（2026-11-30 用户定）

> 由来：DSPARK 调试中一度靠「加一条 print → 重启实例 → 看日志」推进，单次启停 12–15 分钟
> （模型加载 + 图捕获），一晚只能试两三个假设。真正修掉 verify 行数缺陷（`Expected 6, got 1`）
> 靠的是读完 `_output_rows / _slice_output / _alloc_full_buffer` 三处代码 + 离线单测，
> 而不是再启一次服务。

1. **重启只当里程碑验证**：单次启停 ≥15 分钟的实例（ds41f 生产 `31010` / `:8700`、spec `31011`）
   **只允许**在「改动已自审 + 离线验证通过 + 预期结果写成可观测判据」之后使用，
   不得用于试探性观察。
2. **禁止调参式开发**：不允许「改一行 → 重启 → 看有没有变好」。一轮改动必须能写成
   **现象 → 代码依据（`文件:行`）→ 根因 → 修法 → 预期日志/数值** 五段，否则不许重启。
3. **代码先自审再上机**：
   - 读完整调用链（谁产生、谁截断、谁消费），不要只盯报错那一行；
   - 改共享基础设施必须先写离线单测（CPU 张量 + stub 即可）并 `py_compile` 全通过；
   - 幂等补丁脚本必须 `--check` 全 `[skip]`，锚点（`old`）唯一，且**禁止**在未确认
     `--check` 的情况下直接跑应用模式（会二次包装/重复插入）。
4. **多查资料**：先核对上游契约，不造与上游契约冲突的补丁；有上游 PR/文档就引用出处。
5. **算法改动先过 micro bench / 单元测试**：任何算法或数值路径的改动必须先有 **micro bench 或单元测试**
   给出达标数字（对比基线、误差与耗时都要有），**达标后**才允许合入主代码、进入「等里程碑测试」状态。
6. **一次只改一个可失败因素**，并写明回滚路径（`.bak_*` / tag / commit id）。


## 0. ⛔ 铁律：ds41f 是 causal encoder-decoder，**prefill 只用前 20 层**

- ds41f 的 prompt 处理（prefill）**只走前 20 层**；后 20 层只在 decode 阶段参与。
- ⇒ 所有 prefill 的算账、瓶颈分析、优化目标**一律按 20 层口径**：
  - H2D 只需 `20 × 6.9 GB = 138 GB`（不是 276 GB）；
  - 计算量只有 20 层（不是 40 层）；
  - 每层允许耗时 = `8.192 s / 20 = 410 ms`（1000 tok/s）、`4.1 s / 20 = 205 ms`（2000 tok/s）。
- 看到「40 层」的算账出现在 prefill 语境里 ⇒ 直接判定为错误，重算。


## 0.0.1 decode 机制验证顺序（2026-11-30 用户定，禁止跳步）

热专家不是“一个开关”，而是三步机制，每步独立判据（台账 #458）：
1. **GPU decode 速度非常高**：用 1–2 层常驻权重做 microbench（不加载真实 KV、不起全量服务）；
2. **命中热专家时速度接近第 1 步**：只走命中路径，确认命中不引入额外固定延迟；
3. **未命中专家由 CPU 算，且不搬专家**：只搬 10 KB 级激活；CPU 成本随命中率线性下降。

若机制没生效，按固定归因树排查，**不许先调参数**：① GPU 计算有问题 ② CPU 读取显存中的 KV 有问题 ③ 链条中存在固定延迟。


## 0.0.2 micro bench 执行纪律（2026-12-01 用户定）

1. **必须有墙钟预算**：用「跑够 X 秒或 N 次，取先到者」，禁止固定大迭代数挂死。
2. **计时前先验「真的写入了」**：两组不同输入各跑一次，输出必须逐元素都变。
3. **设备张量必须在计时循环外**：`x.to(dev)` / `w.to(dev)` 不得放进 lambda。
4. **数值先过再计时**：先做最小形状对拍，过了再测全量。


## 0.0 纠错台账（必读）

用户纠正过的条目统一记在 `/root/lvllm/USER_QA_LEDGER.md`（append-only），铁律见 `/root/lvllm/IRON_RULES.md`（W1–W6）。
⛔ **不许在本仓库另建 QA 账本**。动手前先读该台账最近条目。


## 0.3 执行自检（W6）

动手前必须过三问：
1. 要杀/重启的**具体对象**与 PID 核对了吗？（禁止 `pkill -f`）
2. 这条命令会超过 **90 s** 吗？（超了拆成后台执行 + ≤60 s 短轮询）
3. 我引用的事实（层数/口径/上游行为）**出处**写进回复了吗？


## 4. 方法纪律（跨平台通用）

1. ⛔ **禁止**在未查上游文档 / 未读本地源码 / 未反汇编 / 未标定带宽峰值前，断言“本机缺某能力”。
2. 任何“慢 N 倍”的结论必须同时给：**实测值、理论下限（带宽或峰值）、达成率**。
3. 自己写的低效实现**不能**作为硬件能力的证据。
4. 结论必须标注来源：`实测` / `源码` / `反汇编` / `厂商标称` / `推断`；**推断不得单独作为结论**。


## 6. 目录结构（方案 B：单仓解耦 Monorepo）

```
AGENTS.md                本文件（根路由与共享纪律）
README.md                项目简介与结果速览
cuda/                    NVIDIA CUDA 后端（独立包骨架 pyproject.toml + AGENTS.md）
  a100/                  A100 SM80 优化栈、TieredSparseKV（tiered_sparse_kv.py / sm80_tiered_kv_kernels.cu / cpu_tiered_kv_gather.cpp）、docker/ 运行时与 deploy_a100.py SSOT
  sm120/                 RTX PRO 6000 SM120 整层混合卸载与 Colab 工具链
  thor/                  Jetson AGX Thor SM110 优化栈
  xiaotu_sglang_cuda/    未来 SGLang v1.0+ 插件迁移入口包
musa/                    摩尔线程 MUSA 后端（AGENTS.md）
  src/                   sglang-musa overlay 源码
  tools/                 MUSA 构建（build_musa_so.sh）、启动、压测、部署与 csrc/
  patches/               sglang-musa diff 与 musa_graph_alloc/
  m1000/                 MTT M1000 (MP22) 适配与 overlay 构建
  probe/                 精度、带宽、图捕获、LSA AR 探针
  scripts/               启动与检查脚本
common/                  跨后端共享组件
  patches/               4 个 GPU 无关 SGLang 补丁器
  deploy/                gateway/ 与 sticky_router.py
tests/                   全仓库单元测试（覆盖 cuda / musa / common）
dev-docs/                报告（append-only）、协议引用、状态台账与 repro/ar_cpp/（供 MUSA 构建归档）
  A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md
  HARDWARE_TUNING_GUIDE.md
  A100_DEPLOY_AND_PERF_REPORT.md
  MUSA_PERF_PITFALLS.md
  XTIER_V025_DS_SPEEDUP_ANALYSIS.md
```
