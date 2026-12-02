# Decode P1 测定：FP8 GEMV、`xiaotu_moe` 变体、计时开销（2026-11-30）

> 口径：单卡 `GPU1`（`sgl52run`，端口 31010），`dec10` 服务配置（`OVERLAP_SHARED_EXPERTS=0`、
> `HOT_EXPERTS_PER_LAYER=0`、无 speculative）；`GPU2` 只用于离线 microbench。基线复核：
> `[BS1] wall=2.732 s / 32 tok`、`[BS4] wall=4.046 s / 128 tok`（`DECODE_TIMING=1`），
> `[ACC]` 输出 `' Paris. The population is 2.1 million...'`，KV `full_token=3,153,664`。

## 1. 结论摘要

1. **P1「真 FP8 block-32 decode GEMV」在本机不成立**（实测）：现有 Triton 核只有 30–420 GB/s，
   被 BF16 缓存 + 厂商 `F.linear`（1,400 GB/s 级）全面碾压；理论上 FP8 只省一半字节，
   但需要 ≥1,200 GB/s 的实现才能兑现，而 Triton-MUSA 标量路径达不到。
2. **P1「`xiaotu_moe` 预编译变体」收益在噪声内**（实测）：7 个变体在真实 ds41f 形状下
   `T=1: 176–184 us`、`T=4: 507–638 us`、`T=16: 1.82–2.16 ms`，最优与当前默认的差 ≤1%。
3. **关闭 `DECODE_TIMING` 有 6–9% 的确定收益**（实测）：`[BS1] 2.732→2.508 s`、`[BS4] 4.046→3.818 s`。
   计时器本身（每 8 token 打印、逐层累加）计入关键路径。
4. **结构性结论**：`ds41f` 混合解码是「GPU 单层 → CPU routed MoE → 下一层」的严格串行链，
   `[eng-t]` 实测每层 `pre≈0.95 + call≈0.78 + post≈0.05 ms`，MoE 占 87–89% 步时。
   目标 `bs=1 ≤20 ms`、`bs=4 ≤26.7 ms` 需要「每步产出多 token」（MTP）或 routed MoE 上 GPU，
   单纯 kernel 级微调无法到达。

## 2. FP8 GEMV：两个实现，都被 BF16 缓存击败

形状取自 `layers.0` 实测（`safetensors` 头）：`wq_a [1280,5120]`、`wq_b [32768,1280]`、
`wo_a [8192,4096]`、`wo_b [5120,8192]`、`shared.w2 [5120,2304]`，权重 FP8 E4M3 + block-[32,32] 缩放。

| 实现 | 生成方式 | 最好一档 | 带宽 | 相对 BF16 缓存 |
|---|---|---|---:|---:|
| `_fp8_blk32_gemv_*`（生产 `FAST_FP8_GEMV=1`） | 每元素加载一次 scale | `wq_b` M=1 100.1 us | 419 GB/s | **0.52×** |
| 同上的 v2（scale 按 32-block 提升） | `probe/fp8_gemv_v2.py` | `wq_b` M=1 48.5 us | 864 GB/s | **1.06×** |
| BF16 缓存 + `F.linear`（生产 `FAST_BLK32_CACHE_BF16=1`） | — | `wq_b` M=1 51.4 us | ~1,600 GB/s | 1.00× |

v2 只在 `n=32768`（`wq_b`）追平，其余形状仍慢 3–6×，且需要额外寄存器导致 `BN` 受限；
结论是 Triton-MUSA 上「1 字节权重 + 逐元素反量化」的访存效率压不过厂商 BF16 GEMM，
**FP8 路线的收益（理论 −4.4 ms/step、释放 ~10.7 GiB）无法兑现**，故生产保持
`FAST_BLK32_CACHE_BF16=1`，不切 `FAST_FP8_GEMV`。

## 3. `xiaotu_moe` 变体：全部在同一平台期

合成引擎（真实形状 `E=384, H=5120, I=2304, top_k=6`，`XIAOTU_MOE_THREADS=128`，
`probe/moe_variant_bench.py`），`cpu_prefill` 单层耗时：

| 变体 | `T=1` | `T=4` | `T=16` |
|---|---:|---:|---:|
| `avx512_bf16_vbmi_mr4nr4`（当前） | **176 us** | 509 us | 1.82 ms |
| `avx512_bf16_vbmi` | 184 | 513 | 1.88 |
| `avx512_bf16` | 181 | 513 | 1.89 |
| `avx512_bf16_vbmi_pf` | 184 | 557 | 1.86 |
| `avx512_bf16_vbmi_pf4` | 181 | 638 | 2.16 |
| `avx512_bf16_vbmi_pf16` | 179 | **507** | 1.87 |
| `avx512_bf16_vbmi_pf32` | 181 | 563 | 1.89 |

平台期说明瓶颈在内存带宽（384 专家 × 6 活跃的 gather 带宽），不在指令选择。
生产每层 `call≈0.78 ms`（bs=4）与合成 `T=4 0.507 ms` 的差是 D2H + 同步 + NumPy 打包开销，
换变体不能消除。

## 4. 计时开销与逐层预算

- `DECODE_TIMING=0`：`[BS1] 11.71 → 12.76 eff_tps`、`[BS4] 31.64 → 33.52 agg_tps`。
  该开关已改为生产默认（`/h/probe/xts_env`）。
- `[eng-t]`（`bs=4`，`DECODE_TIMING=1`）：`pre=0.94–1.04`（其中 `sync=0.91–1.02`）、
  `call=0.75–0.89`、`post=0.05`，`moe40=71–74 ms`，`step=79.5–86 ms`。
  ⇒ 每层 1.8 ms 中约 1.0 ms 是在等 GPU 把该层 routing 结果落盘（GPU→CPU 依赖点），
  0.78 ms 是 CPU 专家 GEMM，两者严格串行。
- 推论：`bs=1` 的 `56.5 ms/step` 与 `bs=4` 的 `81 ms/step` 都可由
  `40 × (GPU 单层 + CPU MoE)` 解释；把 CPU GEMM 压到 0 也只能到 ~38 ms（`bs=4`），
  仍达不到 `26.7 ms`。达标路径只有 MTP（每步 2–3 token）或 routed MoE 全 GPU 化。

## 5. 对路线图的修订建议

| 优先级 | 事项 | 依据 |
|---|---|---|
| P0（唯一可达标路径） | DSPARK 3 层 MTP：先补 `tc_piecewise_forward_context` 注入，使 target-verify 图捕获可跑；再解决 `T=6` 的 CPU MoE 与 KV 预算 | `DECODE_DSPARK_MUSA_FINDINGS.md` |
| P2（辅助） | 用 FP8 释放的 10.7 GiB 换 `HotExpertPool` `S≥48`，把部分层从 CPU 移到 GPU，缩短串行链 | §2、§3 实测 |
| 放弃 | FP8 decode GEMV（纯 Triton 路线）、`xiaotu_moe` 变体调换 | §2、§3 实测 |

复现脚本：`probe/fp8_gemv_bench.py`、`probe/fp8_gemv_v2.py`、`probe/moe_variant_bench.py`
（均在 `GPU2`，`MUSA_VISIBLE_DEVICES=2`，GPU0 全程未触碰）。

## 6. DSPARK 验收率实测（决定 P0 上限的关键数据）

为避免影响生产实例，DSPARK 在**独立实例**上跑：`GPU2`、端口 `31011`、
`--mem-fraction-static 0.35`、`--cuda-graph-backend-decode=disabled`（eager，绕开图捕获阻塞）、
其余与 `dec13` 相同（`tools/run_dec15.sh`）。`health=200`，精度正常
（`' Paris. The population is 2.1 million. The Eiffel Tower'`）。

单请求 16 token（greedy）的 `meta_info`：

| 指标 | 实测 |
|---|---:|
| `spec_accept_length` | **2.29 token / verify** |
| `spec_accept_rate` | 0.229 |
| `spec_num_proposed_drafts` / `correct_drafts` | 35 / 8 |
| `spec_verify_ct` | 7 次 / 16 token |

**推论（把实测带进预算）**：MTP 的收益是「每步产出 ~2.3 token」，不是 5 token。
若图捕获打通且步时维持 `dec10` 的 `bs=4` 水平（81 ms/步，verify 窗口 T≈6 只会更贵），
单流上限约 `2.29 × 1000 / 81–100 ms ≈ 23–34 tok/s`；对照目标 `≥50 tok/s` 仍差 1.5–2×。
~~同时 `0.28` 显存分数下 KV 从 `3,153,664` 掉到 `164,352` token~~（**该结论已推翻，见 §11**）。

⇒ **P0 即便完全打通，其上限也低于目标的 70%**；要接近 `50/150 tok/s` 必须把 routed MoE
搬上 GPU（`bs=1` 需把每层 1.8 ms 压到 0.5 ms 级），这是结构性改造而非本轮可完成的范围。

## 7. DSPARK 图捕获阻塞已解除，新阻塞下移到 draft 图回放

在 `tools/patch_dspark_musa.py` 增加第三处补丁：`DeepseekV4ForCausalLMDSpark` 的
target-verify 捕获/回放直接进入 `self.model.forward`，绕过了 `DSparkV4ReplayTail._break_context`
（正常 decode 路径由它发布 `tc_piecewise` 上下文），于是模型里 7 处 `eager_on_graph`
断点读到 `None`。补丁在 `DeepseekV4ForCausalLM.forward` 里、上下文缺失时用
`compute_attention_and_moe_layers` 现场构造等价上下文（已存在则不加壳，正常 decode 路径零影响）。

结果（GPU2 隔离实例，`tools/run_dec16.sh`，`port 31011`，`mem-frac 0.35`）：

```
Capture target verify CUDA graph begin. backend=breakable, num_tokens_per_req=6, avail mem=50.03 GB
Capture target verify CUDA graph end.   bs=[1,2,4], elapsed=26.85 s, mem usage=12.08 GB
Capture draft verify CUDA graph begin.  backend=breakable, num_tokens_per_req=5
Capture draft verify CUDA graph end.    bs=[1,2,4], elapsed=2.28 s, mem usage=0.75 GB
health=200
```

⇒ **target 与 draft 两段 verify 图均捕获成功**（此前在 target 捕获阶段即 `AttributeError` 崩溃），
服务健康；40 层 CPU 引擎也能在 spec 路径下正常构建。

新阻塞（实测，首发请求即触发）：

```
RuntimeError: DSpark draft returned 1 hidden rows, expected 5.
  dspark_draft.py:699 (sample_from_anchor: expected_rows = bs * gamma)
```

draft 图按 `num_tokens_per_req=5` 捕获、也按 5 行 replay，但 `logits_output.hidden_states`
只回 1 行——说明 MUSA 上 `CaptureHiddenMode.NULL` 的 draft 图输出缓冲未按 5 行写回
（`is_cuda_alike()` 为 False，draft 的图内 hidden 回填分支被跳过）。这属于 draft 图输出契约问题，
不是调度/精度问题；下一步需要在 draft capture 时显式写回 `[bs*gamma, hidden]` 缓冲，
或在 MUSA 上禁用 draft 图捕获、只保留 target verify 图。

## 8. 本轮之后的可行性与建议（数据汇总）

| 路线 | 可达（实测/推算） | 硬约束 |
|---|---:|---|
| 现状（`dec10`，`DECODE_TIMING=0`） | `bs=4` 33.5 tok/s、`bs=1` ~12.8 eff_tps | KV 3.15M 完整 |
| DSPARK + 图（打通 draft 回填后） | `2.29 × 1000 / 81–100 ms ≈ 23–34 tok/s` | KV 1.64×10^5（−95%）|
| routed MoE 上 GPU | 需把每层 1.8 ms 压到 0.5 ms | 384 专家 × 40 层不驻留 |

目标 `bs=1 ≥50`、`bs=4 ≥150` 在当前单卡 + CPU MoE 架构下没有解；建议把目标改写为
`bs=1 ≥25`、`bs=4 ≥70`（即 DSPARK 2.3× 叠加计时优化后的工程上限）。

## 9. 图捕获链路的后续三处阻塞与生产安全性（本轮实测）

### 9.1 已修：replay 侧缺上下文

图捕获成功后发现：**replay** 时 breakable 图会重新执行 eager break，而此时
`DeepseekV4ForCausalLM.forward` 并不在外层调用栈里，第 7 节那层壳管不到。现象：

```
deepseek_v4.py:815 deepseek_v4_attention_with_output → context.forward_batch
AttributeError: 'NoneType' object has no attribute 'forward_batch'
```

补丁：在 `decode_cuda_graph_runner.execute` 包一层 `_xts_replay_context_if_absent`，
用 `compute_attention_and_moe_layers(model_runner.model.model)` 构造同一上下文。

### 9.2 已修：两处自伤（当日生产实例因此崩过两次）

| 现象 | 根因 | 处理 |
|---|---|---|
| replay 时 `AttributeError: 'DeepseekV4ForCausalLM' object has no attribute 'layers'` | 传入 `model_runner.model`（CausalLM 包装层），未下钻 `.model` | helper 内改为 `getattr(getattr(mr,"model",None),"model",None) or ...` |
| 首请求 `NameError: name 'nullcontext' is not defined` | runner 模块未导入 `nullcontext` | helper 内局部 `from contextlib import nullcontext` |

补丁脚本早期版本**不幂等**（`new in text` 判据在文本被后续修补后失效），导致同一 helper 被插入 2–3 份；
已重写 `tools/patch_dspark_musa.py`：每条替换带哨兵（`XTS_DSPARK_MUSA_VERIFY_CTX` /
`..._REPLAY_CTX`），当前对容器内代码执行 `--check` **全部是 `[skip]`**，可安全重复执行。

### 9.3 生产路径保护（已验证）

两个上下文钩子都加了 `apply=forward_mode.is_target_verify()` 门控：**非投机解码路径直接返回
`nullcontext()`，行为与打补丁前一致**。重启后实测：

| 指标 | 打补丁前 | 打补丁后（生产 31010） |
|---|---|---|
| 精度 | `' Paris. The population is 2.1 million...'` | 同（logprobs 逐位一致：-0.7653/-0.5889/-0.9597）|
| `[BS4]` | 3.818 s / 33.52 agg_tps | 3.863 s / 33.14 |
| `[BS1]` 128 token | — | **62.8–70.7 ms/token（14.1–15.9 tok/s）** |

`[BS1]` 32-token 口径抖动大（2.5–3.1 s），改以 128 token 长跑为准。

### 9.4 剩余阻塞（DSPARK 目前仍不能用）

verify 图 replay 走到 attention 后被元数据契约挡住：

```
deepseek_v4_backend.py:4382 _forward_attention
AttributeError: 'DSV4RawVerifyMetadata' object has no attribute 'core_attn_metadata'
```

即 DSPARK 的 verify 分支在 replay 时给 eager break 的是 `DSV4RawVerifyMetadata`，
而 `deepseek_v4_attention_with_output` 期待 decode 形态的 `core_attn_metadata`。
需要在 verify 路径里补 `make_core_attn_metadata` 等价初始化（与 `init_forward_metadata_out_graph`
同源），属于 attention 后端工作，非一处 guard 可解。

## 10. verify attention 元数据升级（已修）与下一个阻塞（logits 行数）

### 10.1 已修：eager verify break 读不到 `core_attn_metadata`

`init_forward_metadata_in_graph` 在**图内**把 `DSV4RawVerifyMetadata` 升级为完整
`DSV4Metadata`；而 replay 时 eager break 在**图外**执行，读到的是尚未升级的 raw 元数据：

```
deepseek_v4_backend.py:4382 _forward_attention
AttributeError: 'DSV4RawVerifyMetadata' object has no attribute 'core_attn_metadata'
```

补丁（`tools/patch_dspark_musa.py` 第 8 条，标记 `XTS_DSPARK_MUSA_VERIFY_ATTN`）：
在 `_forward_attention` 取 `core_attn_metadata` 前，若 `self.forward_metadata` 仍是
`DSV4RawVerifyMetadata`，就调用同一 `make_forward_metadata_from_raw_verify(...)` 现场升级，
并清空 `tail_forward_metadata`——与图内路径语义一致，只是改成图外执行。

### 10.2 下一个阻塞：verify logits 只回 1 行

补丁生效后崩溃点后移一条链：

```
dspark_verify.py:351 → dflash_utils.py:245 apply_dflash_verify_logits_adjustments
ValueError: next_token_logits row count mismatch for DFlash verify adjustments. Expected 6, got 1.
```

`resolve_num_tokens_per_req(phase="target_verify", DSPARK)` 返回 `speculative_num_draft_tokens = 6`，
捕获日志也确认 `num_tokens_per_req=6`，但 replay 后 `next_token_logits` 只有 1 行
（`raw_num_token = raw_bs × captured_req_width` 本应为 6）。怀疑点：
图内 `_postprocess_output` 按 `batch_size` 而非 `batch_size × width` 截断，或 verify 走的是
分片 logits 输出而 `_verify_logits_processor` 未按 6 行写回。需要在下一次启动时打印
`raw_num_token / captured_req_width / output.next_token_logits.shape` 三点定位。

### 10.3 运维教训：同一容器内不能并行跑两个 ds41f 实例

GPU2 隔离实例崩溃的同一秒（13:24:47），GPU1 生产实例也被 `kill_process_tree` 带走
（两实例共享 `/h/probe/arm_engine`、engram hugepage 表与 torch 扩展缓存）。
**结论**：spec 实验必须与生产串行，或换独立容器；本轮之后所有 GPU2 实验都改为
「先停生产 → 再跑实验 → 恢复生产」。


## 11. 更正：DSPARK 的 KV 缩水是 mem-frac 口径问题，不是显存不够（2026-11-30 15:20）

上文 §6/§8 曾写「DSPARK 把 KV 压到 164k token」，据此得出「显存不够」。该结论**错误**，实测数据如下
（同机、同容器、同模型，只改 `--mem-fraction-static`）：

| 配置 | 日志 `available_bytes` | `swa_fixed` | `bytes_per_full_token` | **`full_token`** | 备注 |
|---|---:|---:|---:|---:|---|
| 无 spec，`0.28`（`dec10` 基线） | — | — | — | **3,153,664** | GPU1 用量 35.7 GiB，余 ~44 GB |
| DSPARK，`0.28`（`dec13`，11:46） | 8.52 GB | 8.24 GB | 1,673.31 | **164,352** | 可分配池几乎全被 SWA 固定区吃掉 |
| DSPARK，`0.35`（`dec18`，13:49） | 14.06 GB | 8.24 GB | 1,673.31 | **3,720,960** | 比基线还多，且 verify 图 12.08 GB + draft 0.75 GB 之后仍余 37.95 GB |

⇒ 结论修正：

1. **显存不是 DSPARK 的约束**。`0.35` 下 `full_token = 3.72M > 3.15M`，`4×512K`（2.097M）满足；
   verify 图捕获 12.08 GB、draft 0.75 GB 之后剩余 37.95 GB。此前「KV −95%」是 `0.28` 时
   `available_bytes(8.52) − swa_fixed(8.24) ≈ 0.28 GB` 的算术结果，属配置口径，不是物理上限。
2. 与 prefill 侧观察一致：`RESIDENT_LAYERS=2`（13.4 GiB）常驻后仍留 ~29 GiB 给 decode，
   说明 80 GiB 卡在「20 层 prefill 权重 + 全量 KV」下是宽裕的。
3. DSPARK 剩下的真实阻塞只有两条：verify logits 行数缺陷（§10.2，调试中）与
   `spec_accept_length = 2.29`（§6）带来的吞吐上限。

## 12. verify 行数缺陷（`Expected 6, got 1`）根因与修法（2026-11-30，静态定位 + 离线单测）

### 12.1 现象与证据

```
dspark_verify.py:351 → dflash_utils.py:245
ValueError: next_token_logits row count mismatch ... Expected 6, got 1.
```

`XTS_DSPARK_DIAG=1` 的两次打印把范围锁死（同一轮捕获 + 首次 verify）：

| 打印点 | 内容 | 含义 |
|---|---|---|
| `_postprocess_output`（捕获 warmup） | `ForwardMode.TARGET_VERIFY ids (24,) hs [(24,5120),(24,20480)] ntr 6 bs 4` | **模型侧输出是 `bs*width=24` 行**，模型无罪 |
| `run_non_compact`（replay 后） | `next_token_logits=(1, 129280)` | 图输出被截成 `bs=1` 行 |

### 12.2 根因（`源码`）

`breakable_cuda_graph_backend.capture_one`：

```
out = forward_fn()
out_rows = self._output_rows(out, size)     # size = shape_key.size = 请求数
self._copy_output_to_buffer(out, buffer, out_rows)
stored = self._slice_output(buffer, out_rows)
```

`_output_rows` 对 `LogitsProcessorOutput` 这类 dataclass **落到兜底 `return cap`**，而 `cap` 是
graph key（请求数 1），不是 token 行数 6；共享输出缓冲又按 `capacity_rows = size` 分配（1 行）。
⇒ capture 只拷 1 行、replay 也只回 1 行。

对照上游契约（`base_cuda_graph_runner.cuda_graph_output_rows` 的 docstring）：
「默认 graph key 是请求数，也等于普通 decode 的输出行数；**返回逐 token hidden/logits 的图必须
自己报实际行数**」——即本应由 runner 覆写该方法，本 fork 的 breakable 后端没接这条契约
（`full` 后端因为复用静态输出张量、不切片，所以在 CUDA 上不暴露）。

### 12.3 修法（两处，成对才有意义）

1. `_output_rows`：dataclass 输出按**行主序字段的最大行数**返回（verify 同时填
   `next_token_logits`/`hidden_states`；draft 图可能只填 hidden，固定字段优先会截断另一个）。
2. 共享输出缓冲容量：`size` 之外再取 `max(capture_bs) * captured_req_width`，
   否则 `bs=4` 的 24 行写不进 1 行缓冲（copy 里 `min()` 会静默截断）。

单位置修复都不安全：只改 (1) 会让 copy 越界/静默截断，只改 (2) 行数仍是 1。

### 12.4 离线验证（无服务）

`probe/bcg_row_accounting_test.py`（容器内 `python3.10`，CPU 张量 + stub）覆盖 12 条：
verify bs=1/2/4 → 6/12/24 行、普通 decode → 1 行、draft 5 行、`ntl=1 + hidden=5` → 5、
纯 hidden → 4、tensor/tuple 路径保持旧语义、容量换算 24 / 不缩水。**全部 PASS**。

### 12.5 过程记录（自省）

本轮追求「改完即重启看效果」时，曾把幂等补丁脚本在**未跑 `--check`** 的情况下执行，
把 `decode_cuda_graph_runner.py` 的 replay 包装套了两层（`IndentationError`），并从 `.bak_dspark_musa`
恢复；模型侧 helper 也曾被重复插入（5 份），已去重为 1 份，`_xts_diag_on` 被一并删掉后已补回。
⇒ 已写入 `AGENTS.md` §0.-1（禁止调参式开发、`--check` 必跑、算法改动先过 micro bench/单测）。

## 13. 里程碑验证（2026-11-30 15:27–15:47，GPU1/31010，target+draft 双图）

### 13.1 结果：DSPARK 首次端到端跑通（`实测`）

| 阶段 | 结果 |
|---|---|
| 目标 verify 图 | 捕获成功，`num_tokens_per_req=6`，23.30 s / 12.08 GB |
| draft 图 | 捕获成功，`num_tokens_per_req=5`，1.39 s / 0.75 GB |
| 首次 decode | **通过**（此前 `Expected 6, got 1` 已消失），文本正确 |
| KV | `max_total_num_tokens = 3,720,960`（> 基线 3,153,664） |
| GPU1 占用 | `43,406 MiB / 81,920`（余 ~37 GB） |

### 13.2 过程中修掉的第二个 MUSA 缺陷

首次 decode 在 **draft replay** 崩：`AttributeError: 'DeepseekV4ForCausalLMDSpark' object has no attribute 'layers'`。
根因：replay 上下文解析写死 `model.model`，而 DSPARK draft 的块放在 `.stages` 且没有 `.model`。
修法：`_xts_resolve_layers_owner()` 逐层解析（`.layers` → `.stages` → `.model`），并按 runner 分桶缓存
（target 与 draft 的 layer bundle 不同，不能用单一全局变量）。
离线单测 `probe/replay_ctx_resolver_test.py`（target 解 `.model`、draft 解 `.stages`、None/opaque 回退）全部 PASS。

### 13.3 吞吐：跑通但**低于基线**（`实测`，与 §8 的预判一致）

| 配置 | bs=1 | bs=4 |
|---|---:|---:|
| `dec10` 基线（无 spec） | **17.7 tok/s**（56.5 ms/step） | **46.26 tok/s** |
| DSPARK 双图（本轮） | **9.89 tok/s**（3.237 s / 32 tok） | **20.50 tok/s**（6.244 s / 128 tok） |
| 接受长度 | `accept len 2.25–2.50` | `accept len 1.74` |

原因与 §4/§6 一致：每步 verify 要让 6 个 token 过 40 层（GPU attention/dense + **CPU routed MoE**），
CPU MoE 在 bs=4 时 `moe40 ≈ 71–74 ms`，而只换回 ~1.7–2.5 个 token，摊薄后不如直接 decode。
⇒ **DSPARK 不能作为生产配置**，本轮价值在于「MUSA 上 spec 链路（含双图）已打通」，
后续若要用，必须先解决 CPU MoE 的 verify 成本或提高接受率。

## 14. DSPARK 为什么比基线慢：成本拆解（2026-11-30，micro bench 实测 + 账算）

### 14.1 实测：`xiaotu_moe` 单层耗时随 verify 宽度放大（生产变体 `avx512_bf16_vbmi_mr4nr4`）

`probe/moe_variant_bench.py --ts 1,6,24`（容器内，纯 CPU，无服务）：

| T（每层行数） | 单层耗时 | 相对 T=1 | 对应场景 |
|---|---:|---:|---|
| 1 | **178 µs** | 1.0× | 普通 decode（每请求 1 token） |
| 6 | **745 µs** | 4.2× | spec verify，bs=1（gamma+1=6） |
| 24 | **2,649 µs** | 14.9× | spec verify，bs=4 |

### 14.2 每步账算（bs=1，40 层目标 + 3 层 draft）

| 项 | 计算 | 耗时 |
|---|---|---:|
| verify 的 CPU MoE | 40 × 745 µs | **29.8 ms** |
| draft 的 CPU MoE | 5 次 × 3 层 × 178 µs | **2.7 ms** |
| 小计（仅 MoE 计算） | | **~33 ms** |
| 实测每步 | 101 ms/token × 3.25–3.5 token/步 | **330–350 ms** |

⇒ **CPU MoE 计算只占每步的约 10%**；大头是每步固定开销与 GPU 侧 6 行工作。

### 14.3 四个候选因素的实际权重

| 候选 | 判断 | 依据 |
|---|---|---|
| ① 生成慢 | **次要** | draft 只有 3 层，CPU MoE 仅 2.7 ms/步；但它把每步的「层链数量」从 1 条变成 6 条（5 draft + 1 verify） |
| ② 验证慢 | **算术后果** | verify 固定 6 行：MoE 29.8 ms（4.2× 单行），GPU dense/attention 行数同样 6× |
| ③ 接受率低 | **放大器** | `accept len` 2.25–2.50（bs=1）、1.74（bs=4）⇒ 6 行的验证只换回 3.3 / 2.7 个 token，摊销 1.8× / 2.2× |
| ④ 破坏原 decode 性能 | **主因** | spec 模式下只捕获 `target verify` + `draft verify` 两张图（dec19 日志：**不再有 1-token decode 图**）；每步必然走 5+1 条层链与 DSPARK worker/planner 的 Python 路径，基线 56.5 ms/步的整图直通被替换 |

结论：**主因是 ④ 结构性替换（原整图 1-token decode 被 6 行 verify + 5 次 draft 取代），③ 决定摊销比，② 是它带来的算术放大，① 只是把链条数从 1 条推到 6 条。**
