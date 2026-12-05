# DSPARK 推测解码在 MUSA 上的可行性验证（2026-11-30）

> [!NOTE]
> **2026-12-05 状态更新**：MUSA 上 DSPARK 双图捕获与全权重推理均已跑通（见 `tools/patch_dspark_musa.py` 与 MXFP4 热专家池），并已在 S5000 GPU 4 上完成 `block_size=3 / 5 / 7` 的同口径实测扫频。结果证实 `block_size=3` 在 `bs=1` 达到 `20.54 tok/s`（优于基线 `+15.0%`），而原生 `block=5`（`18.42 tok/s`）与外推 `block=7`（`16.61 tok/s`）在常规文本上均不如 `block=3`。完整代码机制分析与数据见 [`DSPARK_BLOCK_SIZE_FEASIBILITY_2026-12.md`](DSPARK_BLOCK_SIZE_FEASIBILITY_2026-12.md)。

> 结论先行（2026-11-30 初始阻断状态记录）：**当前不宜作为 P0 推进**。DSPARK（checkpoint 内置 3 层 MTP）在 MUSA 上可以通过
> 参数校验并完整加载 draft，但**无法进入 decode 图捕获**；退化为 eager 后单 token 耗时
> `583–655 ms`（基线 `dec10` 为 `56.5 ms/step`），且 KV 容量从 `3,153,664` 掉到 `164,352`。
> 三项叠加后，收益为负。下文记录全部实测证据与修复路径。

## 1. 环境与基线

| 项 | 值 |
|---|---|
| 模型 | `DeepSeek-V4.1-Flash-1017`，`text_config.num_nextn_predict_layers = 3`，`dspark_block_size = 5`，`dspark_target_layer_ids = [37,38,39]`，`dspark_markov_rank = 256`，`dspark_n_routed_experts = 128`（`实测`，读 `config.json`）|
| checkpoint | 同一目录内含 `mtp.0/1/2` 共 2,401 个张量（`实测`，`model.safetensors.index.json`）|
| 启动基线 | `tools/run_dec12.sh` 同款参数；`dec10` 配置（`OVERLAP_SHARED_EXPERTS=0`、`HOT_EXPERTS_PER_LAYER=0`）|
| 基线性能 | `bs=1` `56.5 ms/step`；`bs=4` `46.26 tok/s`；KV `3,153,664` tokens（`实测`，见 `HANDOFF_2026-11-30_DECODE.md`）|
| 平台判定 | `torch.cuda.is_available()=False`、`torch.version.cuda=None`、`is_cuda()=False`、`is_cuda_alike()=False`、`is_musa()=True`、`get_device()='musa'`（`实测`）|

## 2. 参数与权重层：通过（需 1 处 patch）

1. `srt/arg_groups/speculative_hook.py` 的 `_handle_dspark` 用
   `cfg.device.startswith(("cuda","npu","xpu"))` 做平台闸门，MUSA 直接抛
   `DSpark speculative decoding only supports CUDA, NPU or XPU device.`（`源码`）。
   patch 后（`tools/patch_dspark_musa.py`）可继续。
2. `checkpoint_bundles_dspark_draft()` 基于 `text_config` 的 `dspark_*` 前缀键判定 draft 是否随
   target checkpoint 打包；本模型满足，因此**无需 `--speculative-draft-model-path`**，
   日志实测：`DSpark draft weights are bundled in the target checkpoint; defaulting
   --speculative-draft-model-path to --model-path`。
3. draft 模型可正常导入并实例化：`DeepseekV4ForCausalLMDSpark` + `DSparkV4PlatformStage`
   （`_is_cuda=False` 时自动选平台 stage），`Load weight end. elapsed=12.40 s`，
   `gamma=5, verify_num_draft_tokens=6, query_token_num=5, sample_from_anchor=True`
   （`实测`，`/h/probe/ds41f_dec13.log`）。
4. `--speculative-algorithm DSPARK` 与 `--enable-decoder-swa-bounded-replay` 官方兼容
   （hook 明确允许 "speculative decoding other than DSpark" 之外的组合）。

## 3. decode 图捕获：失败（关键阻塞）

`capture_decode_graph` 在 spec 模式下走 `memory_phase="target_verify"`，但它仍然复用
`DecodeCudaGraphRunner` + `breakable` 后端；与无 spec 的差别只是 `num_tokens_per_req=6`。

失败链（`实测`，两次独立 launch 复现）：

| 次序 | 位置 | 报错 |
|---|---|---|
| 1 | `deepseek_v4_engram_hash_ids`（`deepseek_v4.py:977`） | `get_tc_piecewise_forward_context()` 为 `None` |
| 2 | `deepseek_v4_attention_with_output`（`deepseek_v4.py:814`） | 同上，且它还需要 `context.attention_layers` |

根因（`源码`）：`deepseek_v4.py` 有 7 处 eager break 从 `get_tc_piecewise_forward_context()`
取 batch；该 context 只由 **prefill 图 runner** 与 **tail replay 的 `_break_context`** 安装。
`dec12` 的 decode 图捕获能跑通，是因为 CED replay 的 tail scope 在 break 之前安装了 context；
DSPARK 的 target-verify 捕获在 tail scope 之前就进入了这些 break。

第 1 处已用「context 缺失即跳过」的方式绕开（`tools/patch_dspark_musa.py`，7 处统一守卫），
但第 2 处不能跳过：`deepseek_v4_attention_with_output` 是真正的 attention 结果写回，跳过会算错。
因此该阻塞需要**在 target-verify 捕获（含 replay）里正确安装 tc-piecewise context**，
而不是简单 guard。

## 4. 退化为 eager：能服务，但慢 10 倍

关闭 decode 图（`--cuda-graph-backend-decode=disabled`，`tools/run_dec14.sh`）后可正常启动：

- `health=200`，`Uvicorn running on 127.0.0.1:31010`，draft 与 target 均加载成功。
- 但稳态 decode 计时（`[dec-t]`，`实测`）：

```
tok=472  tot=582.9 ms/token  get_miss=559.7  gemm=21.6
tok=480  tot=618.0 ms/token  get_miss=594.4  gemm=22.0
tok=488  tot=655.5 ms/token  get_miss=631.4  gemm=22.4
```

`get_miss`（CPU `xiaotu_moe` 取专家）占 `96%` 且随时间恶化（`miss` 计数从 4065 涨到 4695 而
`hit` 冻结在 3904）。基线 `dec10` 的对应量级是 `rest≈8.2 ms/layer`、单 step `81 ms`。
推断（`推断`）：verify 窗口把每层 MoE 的 token 数从 1 抬到 6，而 `RESIDENT_LAYERS=0` +
`HOT_EXPERTS_PER_LAYER=0` 时 CPU 引擎需按层重新搬运，成本随窗口线性放大。

## 5. KV 容量：与「4×512K 不变」约束冲突

同一 `--mem-fraction-static 0.28` 下（`实测`）：

```
DSV4 memory calculation: ... bytes_per_full_token=1673.31, available_bytes=8.52 GB,
  swa_fixed=8.24 GB, full_token=164352
KV pool holds 164352 tokens, fewer than --context-length 1048576.
```

对比基线 `3,153,664` tokens，容量降至 `5.2%`。其中 `swa_fixed=8.24 GB` 由 draft 的 paged SWA
存储占用（日志：`DSV4 SWA storage: worker=draft, storage=paged`）。
即：spec 模式在**不提高 `--mem-fraction-static`** 的前提下必然破坏长上下文约束。

## 6. 结论与后续路径（按性价比排序）

1. **暂缓 DSPARK**：三项成本（图捕获阻塞、eager 慢 10×、KV −95%）都不是单点修补能解决的，
   而 P1「真 FP8 block-32 decode GEMV」与「`xiaotu_moe` 变体压测」是机械性收益，风险低得多。
2. 若重启 DSPARK，需按序完成：
   a. 在 `capture_decode_graph`/verify 捕获与 replay 中安装 `set_tc_piecewise_forward_context`
      （参照 `prefill_cuda_graph_runner._prefill_forward_context` 的构造方式；
      layers 可由 `compute_attention_and_moe_layers(model_runner.model)` 得到）；
   b. 让 CPU `xiaotu_moe` 对 `T=6` 的 verify 批量常驻/批处理（否则 MoE 取数成本 ×6）；
   c. 重新分配显存（提高 `--mem-fraction-static` 或压缩 draft SWA），先恢复 `4×512K`。
3. 已提交的可复用资产：`tools/patch_dspark_musa.py`（幂等 patch + `.bak`）、
   `tools/run_dec13.sh`（图捕获尝试）、`tools/run_dec14.sh`（eager 兜底验证）。
   回退：删除 `srt/arg_groups/speculative_hook.py.bak_dspark_musa`、
   `srt/models/deepseek_v4.py.bak_dspark_musa` 恢复原文件。

## 7. 复现命令

```bash
# 打补丁（容器内，幂等）
ssh musa 'docker exec -i sgl52run bash -lc "export PYTHONPATH=/opt/py52:/h/sglang-qsa/python; python3.10 -"' < tools/patch_dspark_musa.py
# 方案 A：尝试图捕获（当前会停在 target-verify 捕获）
ssh musa 'docker exec -d sgl52run bash /h/probe/run_dec13.sh'
# 方案 B：eager 兜底（可服务，但慢）
ssh musa 'docker exec -d sgl52run bash /h/probe/run_dec14.sh'
# 恢复基线（dec10 配置，overlap=0）
ssh musa 'docker exec -d sgl52run bash /h/probe/run_dec12.sh'
```
