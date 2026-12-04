# Qwen4-35B-A3B-NVFP4 (官方版) MTT S5000 GPU 4 支持与实测报告 (2026-12-04)

> **证据边界声明**：本文档所有数值均严格区分来源：`[实测]` 为本会话在 `musa`（MTT S5000）GPU 4 或本工作树直接命令/日志文件观测结果；`[源码]` 为直接读取源码所得参数、分支逻辑或配置字段；`[理论下限]` 为基于数据量与硬件规格算术推导的结果。

---

## 1. 目标与环境约束

- **目标模型**：官方未修改版 `RadixArk/Qwen4-35B-A3B-NVFP4`（部署路径 `musa:/data/models/Qwen/Qwen4-35B-A3B-NVFP4`，共 35 个文件、`46,920,517,119` 字节、11 个 safetensors 分片含 `124,267` 个张量 `[实测]`）。官方 `config.json` 保持原样未改：`architectures=["Qwen4MoeForConditionalGeneration"]`、`model_type="qwen4_moe"`、`language_model_only=false` `[实测]`。
- **硬件与容器环境 (`[实测]`)**：
  - 宿主机：`musa`（`worker32093`，8× MTT S5000 PH100 81920 MiB，驱动 `5.2.0-server`，`mthreads-gmi` 显示标称显存带宽 `1600GBps`）。
  - 计算卡隔离：仅使用 **GPU 4**（容器 `qwen4-s5000-gpu4`，`MTHREADS_VISIBLE_DEVICES=4`、`MUSA_VISIBLE_DEVICES=0`，`device_count=1`，compute capability `(3, 1)` / `mp_31`）；端口 `31040`。
  - 软件栈：镜像 `xiaotu/sglang-musa52:sgl52run-persist`，`python3.10`、`torch 2.11.0.post2+musa5.2.0`、`torch_musa 2.11.0.post2+musa5.2.0`、`triton 3.2.0`、`transformers 5.6.0`、`safetensors 0.8.0`、`mcc 5.2.0`（容器内未安装 `tiktoken` 与 `flash_attn`）。
- **分支与隔离状态 (`[实测]`)**：
  - 代码开发在独立 git worktree `/root/lvllm/repos/xiaotu-sglang-qwen4`（分支 `features/qwen4`，基线 `master` `fe417a9`），原目录 `/root/lvllm/repos/xiaotu-sglang`（`feature/m1000`）完全未改动。
  - S5000 上运行代码与 `.so` 均置于独立目录 `/home/mccuseradmin/s5000/sgl-qwen4-s5000/python` 与 `/home/mccuseradmin/s5000/musa52_qwen4_so`；GPU 0–3 上在跑服务 `qfn-tp4-serve`（端口 `31004`）全程未受干扰，停服前后 `/health` 均为 `200`。

---

## 2. 模型结构、量化布局与实现方案

### 2.1 模型结构与量化格式 `[源码]`

- **主干结构**：40 层混合架构（`3 * GatedDeltaNet + 1 * QSA` 稀疏全注意力），`hidden_size=2048`、`hc_count=4`、`hc_lowrank=256`、`head_dim=256`、`num_attention_heads=16`、`num_key_value_heads=2`、`moe_intermediate_size=512`、`num_experts=256`、`num_experts_per_tok=8`、`shared_expert_intermediate_size=512`、`vocab_size=248320`、`eos_token_id=248044`。
- **PLE 状态**：`ple_layer_ids=[2]`、`short_conv_layer_ids=[1]`、`short_conv_state_shape=(8192, 9)`、`ple_conv_kernel_size=4`、`ngram_size=3`、`split_ngram_parts=128`。
- **混合精度布局 (`quant=modelopt_mixed`, `quant_algo=MIXED_PRECISION`)**：
  - **MoE 专家权重（NVFP4 g16）**：`gate_proj` / `up_proj` / `down_proj` 采用 `uint8` 打包 FP4 E2M1 + per-16 block E4M3 scale（在 MUSA 上以 `torch.uint8` 存储避免 muDNN FP8 问题）+ F32 `weight_scale_2` / `input_scale`。
  - **非专家线性层（BF16）**：GDN `in_proj_*`、QSA `q/k/v/o`、HyperConnection、Shared Experts、Embedding 及 LM Head 均为 BF16。
  - **PLE Embedding（Pinned Host Offload）**：Layer 1 的 128 个 `shard_0..127` `F8_E4M3` 分片（约 `19.1 GiB` `[实测]`）通过 `QFNMX_PLE_OFFLOAD=1` 常驻主机 pinned 内存，并由 `QFNMX_PLE_HOST_GATHER=1` 走 Triton `host_embedding_gather` 零拷贝查表解包。

### 2.2 新增内核与 SGLang 补丁清单 `[源码]`

1. **MUSA NVFP4 MoE 内核**：[tools/csrc/musa_nvfp4_moe.mu](../tools/csrc/musa_nvfp4_moe.mu)（409 行），使用 `mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31` 编译为 `libmusa_nvfp4_moe.so`，导出：
   - `musa_nvfp4_moe_forward`：小 batch（`M <= XTS_NVFP4_GEMV_MAX_M`，默认 `16`）Decode 路径，warp 并行 BF16×NVFP4 GEMV + SiLU 门控 + 确定性 Down GEMV。
   - `musa_nvfp4_dequant_mat`：Prefill/大 batch（`M > 16`）路径，将激活到的活跃专家权重反量化为 BF16 暂存区后调用 `torch.mm` 计算。
2. **SGLang 自动化补丁脚本**：[tools/patch_sglang_qwen4_s5000.py](../tools/patch_sglang_qwen4_s5000.py)（33 个幂等 `PatchEntry`，覆盖 16 个文件，`--check` 全量 `[skip]` `[实测]`）：
   - **架构与配置识别（#1–#19）**：在 `srt/configs/qwen4_exp.py` 注册 `Qwen4MoeConfig`/`Qwen4MoeTextConfig`/`Qwen4MoeVisionConfig` 并显式定义 `__init__` 绕开 `transformers 5.6.0` `@dataclass_transform` 覆盖继承构造的问题；补齐 `model_config.py`、`update_config.py`、`mrope_rope_index.py`、`layernorm_sp.py`、`mm_utils.py`、`multimodal_processor.py`、`qwen_vl.py`、`base_processor.py`、`server_args.py` 与 `qwen3_5.py`（统一使用 `_QWEN3_5_MOE_TEXT_MODEL_TYPES` 包含 `"qwen4_moe_text"`）。
   - **模型入口与权重保护（#20–#22）**：`qwen4_exp.py` 导出 `Qwen4MoeForConditionalGeneration` 并在 `load_weights` 后清理 `params_dict`；`qwen2_moe.py` 在 `_qfnmx_moe_fast` 中对 `w13_weight_scale_2 is not None` 或 `ModelOptNvFp4FusedMoEMethod` 提前返回 `None`，防止误走 QFN MXFP4 内核。
   - **MUSA NVFP4 MoE 接入（#23–#30）**：在 `srt/layers/quantization/modelopt_quant.py` 的 `ModelOptNvFp4FusedMoEMethod` 中按 `is_musa()` 启用 `self._use_musa_nvfp4`：在 `__init__` 与 `create_weights` 中短路旧版 `MoeRunnerBackend` 缺失方法（`is_lora_marlin`、`is_lora`、`is_flashinfer_megamoe`）；`scale` 以 `uint8` 字节视图加载与保存；`apply()` 使用 `getattr(layer, "_mega_moe_nvfp4", False)` 保护后路由到 `_apply_musa_nvfp4`。
   - **`--language-only` 与 PLE Pool 修复（#31–#33）**：`encode_receiver.py` 的 `_init_mm_processor` 补充 `model_name=server_args.model_path` 以配合无 `config.json` 的 `tokenizer-compat/`；`qwen3_vl.py` 在 `language_only=True` 时跳过构建 `self.visual`（权重加载跳过 333 个视觉张量）；`kv_cache_configurator.py` 在 `_build_hybrid_req_pool` 补充传递 `**self._qfnmx_ple_pool_kwargs()`、`ple_ngram_size` 与 `ple_ngram_eos_token_id`，自动初始化 `ShortConvPool` 与 `NGramPool`。

---

## 3. 离线单元测试与 Microbench (`[实测]`)

测试脚本：[tools/test_qwen4_nvfp4_s5000.py](../tools/test_qwen4_nvfp4_s5000.py)，使用真实 checkpoint Layer 0 Experts `0..7` 与 Layer 1 `shard_0` 在容器 `qwen4-s5000-gpu4`（GPU 4）运行通过（`ALL OFFLINE TESTS PASSED`）：

| 测试项 | 实测结果 | 备注 / 口径 |
|---|---|---|
| `AutoConfig` | `PASS: Qwen4MoeConfig short_conv= [1] (8192, 9)` | `[实测]` 未修改 `config.json` |
| `ModelConfig` | `PASS: quant= modelopt_mixed is_multimodal= True` | `[实测]` `--language-only` |
| `Tokenizer / Processor` | `PASS: prompt_tokens= 32` | `[实测]` `tokenizer-compat/` 无 `tiktoken` |
| `_qfnmx_moe_fast` 守卫 | `PASS` | `[实测]` 携带 `w13_weight_scale_2` 时返回 `None` |
| `musa_nvfp4_dequant_mat` | `gate`: `exact_bf16=True cos=0.999998 rel=0.00286`<br>`down`: `exact_bf16=True cos=0.999999 rel=0.00131` | `[实测]` 真实权重对照参考解包 |
| `GEMV M=1,4,8,16` | `M=1`: `cos1=0.999999 cos2=0.999999 rel1=0.00358 row_delta_min=4.5938`<br>`M=4`: `cos1=1.000000 cos2=0.999999 rel1=0.00241 row_delta_min=3.2188`<br>`M=8`: `cos1=1.000000 cos2=1.000000 rel1=0.00314 row_delta_min=3.4375`<br>`M=16`: `cos1=1.000000 cos2=1.000001 rel1=0.00337 row_delta_min=2.9531` | `[实测]` 含两次不同输入写入检查 |
| `Prefill M=64, 512` (`_apply_musa_nvfp4`) | `M=64`: `cos=0.999985 rel=0.00720`<br>`M=512`: `cos=0.999957 rel=0.00511` | `[实测]` `dequant + torch.mm` |
| `MICROBENCH M=1` (GEMV) | `49.3 us/layer`（40L 合计 `1.97 ms`），`bytes=13.50 MiB`，带宽 `287.2 GB/s` | `[实测]`；脚本内 `[理论下限]` 按 1300 GB/s 标注为 `10.4 us`（`mthreads-gmi` 卡标称 1600GBps，对应 8.44 us） |
| `MICROBENCH M=512` (8 experts) | `3.04 ms/layer`（40L 合计 `121.7 ms`） | `[实测]` |
| `PLE host_embedding_gather` | `scale=0.005127 cos=0.999999 rel=0.00265` | `[实测]` Layer 1 `shard_0` Pinned CPU 零拷贝 |

---

## 4. 在线服务启动、显存/内存占用、正确性与性能

### 4.1 启动参数与资源占用 (`[实测]`)

启动脚本：[tools/run52_qwen4_nvfp4_gpu4.sh](../tools/run52_qwen4_nvfp4_gpu4.sh)（端口 `31040`，`--tp-size 1 --dtype bfloat16 --language-only --mem-fraction-static 0.85 --page-size 64 --disable-radix-cache --chunked-prefill-size 8192 --max-running-requests 32 --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 --reasoning-parser qwen3 --tool-call-parser qwen3_coder`，环境变量 `QFNMX_MOE_KERNEL=0`、`QFNMX_PLE_OFFLOAD=1`、`QFNMX_PLE_HOST_GATHER=1`、`QFNMX_MUSA_POOL=0`、`MUSA_GRAPH_ARENA=1`、`MUSA_GRAPH_ALLOC=1`）。

- **启动阶段实测指标**：
  - 权重加载：`29.30 s`，GPU 权重占用 `22.40 GB`（跳过 333 个视觉权重），可用剩余显存 `56.65 GB`。
  - PLE Host Offload：`pinned host memory (19.1 GiB, torch.float8_e4m3fn)`。
  - 状态与 KV 池：`Mamba Cache`（`max_mamba_cache_size=32`）`conv_state=0.05 GB` + `ssm_state=1.93 GB`；`KV Cache`（BF16，`2,246,976` tokens）`K=21.43 GB` + `V=21.43 GB`。
  - Decode CUDA Graph 捕获：`bs=[1, 2, 4, 8, 16]` 共 5 个图耗时 `9.01 s` 全部成功捕获，占用 `0.62 GB`，捕获后 `avail mem=9.48 GB`。
- **进程级 VRAM 与主机 RSS**：
  - `mthreads-gmi` GPU 4 总显存：压测前空载 `71730 MiB / 81920 MiB`（`sglang::scheduler 71660 MiB` + `python3.10 35 MiB` + `detokenizer 35 MiB`）；压测后峰值 `75360 MiB / 81920 MiB`（`sglang::scheduler 75290 MiB`）；停服后回落至 `0 MiB`。
  - 容器进程 RSS（压测后 `ps`）：`sglang::scheduler` `25,422,172 KB`（含 `19.1 GiB` pinned PLE 词表）、`launch_server` `2,155,628 KB`、`sglang::detokenizer` `2,039,464 KB`。

### 4.2 在线正确性实测 (`tools/bench_qwen4_s5000.py`, `temperature=0, seed=42`) `[实测]`

| 用例 | 输入与配置 | 实测输出摘要 | Token 统计与耗时 |
|---|---|---|---|
| `C1 Arithmetic` | `Compute 37 * 43 + 128 carefully...`（默认 thinking 开启，`--reasoning-parser qwen3`） | 在 `reasoning_content` 中完整推导并给出 `$$\boxed{1719}$$`；`content=''`（注：默认带 thinking 时 `qwen3` 解析器将整段输出归入 `reasoning_content`；关闭 thinking 时正常输出至 `content`） | `prompt=43, completion=349 (reasoning=131), finish=stop, TTFT=2702.8ms, total=10.50s` |
| `C2 Chinese QA` | 三句话解释 MoE 及优势（`enable_thinking=False`） | 准确清晰阐述门控路由、稀疏激活与“大模型效果、小模型开销”优势 | `prompt=41, completion=135, finish=stop, total=4.05s` |
| `C3 Code Gen` | Python `is_palindrome(s: str) -> bool`（`enable_thinking=False`） | 生成完整可运行 `cleaned = [c.lower() for c in s if c.isalnum()]` 实现 | `prompt=50, completion=43, finish=stop, total=2.10s` |
| `C4 Needle ~3K` | 约 2.27K tokens 英文遥测文本中插入 `CRITICAL_CALIBRATION_TOKEN_IS_ALPHA9472`（`enable_thinking=False`） | 精确输出 `CRITICAL_CALIBRATION_TOKEN_IS_ALPHA9472`（验证 QSA + GDN + PLE 长序列链路） | `prompt=2270, completion=13, finish=stop, total=3.79s` |

### 4.3 在线性能基准 (`tools/bench_qwen4_s5000.py`, salted 唯一随机前缀 `[实测]`)

> 注：`bench_qwen4_s5000.py` 中的 `make_salted_prompt` 构造了带盐唯一标识符字符串，实际 BPE token 数约为目标词段的 3.8 倍，下表以服务端返回的真实 `prompt_tokens` 为准；同时启动时启用了 `--disable-radix-cache`，无前缀缓存命中加速。

| 场景 | 实测 Prompt Tokens | 实测生成 Tokens (`ignore_eos=True`) | 吞吐 / 延迟 (`[实测]`) |
|---|---|---|---|
| 单并发 Decode (`bs=1`, rep 0) | `1,966` | `256` | **Decode = `41.97 tok/s`**（`TPOT = 23.83 ms/tok`），`TTFT = 2743.1 ms`，总墙钟 `8.819 s` |
| 单并发 Decode (`bs=1`, rep 1) | `1,966` | `256` | **Decode = `41.61 tok/s`**（`TPOT = 24.03 ms/tok`），`TTFT = 2239.5 ms`，总墙钟 `8.368 s` |
| 并发 Decode (`bs=4`, `N=256/req`) | 合计 `7,772`（~1,943/req） | 合计 `1,024` | **总吞吐 = `75.51 tok/s`**（单路 `18.88 tok/s`），墙钟 `13.561 s` |
| 并发 Decode (`bs=8`, `N=256/req`) | 合计 `15,544`（~1,943/req） | 合计 `2,048` | **总吞吐 = `95.70 tok/s`**（单路 `11.96 tok/s`），墙钟 `21.399 s` |
| Prefill (`target=2048`, 3 次平均) | 平均 `7,767` | `1` | **Prefill = `2,102.8 tok/s`**（单次 `3.958s, 3.571s, 3.552s`，均值 `3.694 s`） |
| Prefill (`target=4096`, 3 次平均) | 平均 `15,531` | `1` | **Prefill = `2,132.6 tok/s`**（单次 `7.986s, 6.993s, 6.868s`，均值 `7.283 s`） |

---

## 5. 复现指令

1. **检查/应用 SGLang 补丁**：
   ```bash
   python3 /home/mccuseradmin/s5000/tools/patch_sglang_qwen4_s5000.py \
     --sglang-root /home/mccuseradmin/s5000/sgl-qwen4-s5000/python/sglang
   python3 /home/mccuseradmin/s5000/tools/patch_sglang_qwen4_s5000.py --check \
     --sglang-root /home/mccuseradmin/s5000/sgl-qwen4-s5000/python/sglang
   ```
2. **编译 `mp_31` NVFP4 MoE 内核（容器内）**：
   ```bash
   /opt/musa52/musa/bin/mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
     /h/tools/musa_nvfp4_moe.mu -o /h/musa52_qwen4_so/libmusa_nvfp4_moe.so
   ```
3. **运行离线单元测试与 Microbench（容器 `qwen4-s5000-gpu4` 内 GPU 4）**：
   ```bash
   export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
   export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
   export PYTHONPATH=/opt/py52:/h/sgl-qwen4-s5000/python QFNMX_SO_DIR=/h/musa52_qwen4_so
   python3.10 /h/tools/test_qwen4_nvfp4_s5000.py
   ```
4. **启动 GPU 4 服务与运行在线基准**：
   ```bash
   docker exec -d qwen4-s5000-gpu4 bash /h/run52_qwen4_nvfp4_gpu4.sh
   python3 -u /home/mccuseradmin/s5000/tools/bench_qwen4_s5000.py
   ```
