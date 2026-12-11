# 单张 A100 PCIe 40GB（`sm_80`）`Qwen4-35B-A3B-NVFP4` 推理优化技术报告

> **目标环境与服务约束**：单卡 `NVIDIA A100-PCIE-40GB`（`sm_80`，108 SMs，40 MB L2 Cache，1,555 GB/s HBM2，GPU0 独立运行 `:8701`，与 GPU1+2 `:8700` `DeepSeek-V4.1-Flash` 及 CPU `:8800` 严格隔离）；模型 `Qwen4-35B-A3B-NVFP4`（PLE Pinned 卸载、`--mamba-ssm-dtype bfloat16`、上下文 `262,144` / `~256K` KV Cache、最大并发 `max_running_requests=16`、SDPA 视觉塔、完整 Thinking 模式与随机采样支持）。

---

## 1. 优化前瓶颈诊断（为何同模型在 A100 此前单流仅 ~114 tok/s）

虽然 A100 PCIe 40GB 的 HBM2 带宽（`1,555 GB/s`）与峰值算力均显著高于 Jetson AGX Thor（`256 GB/s`），但优化前 A100 GPU0 实例处于以下受限状态：

1. **未启用 MTP 投机解码（每步仅生成 1 token）**：
   - 基线部署仅运行单步自回归（`bs=1: 114.65 tok/s`，`TPOT = 8.72 ms`）。
   - 若直接无压缩开启 `NEXTN` MTP，草稿层会引入 `1.50 GiB` BF16 专家权重，且每步 3 次 Draft rollout 会连续反复读取 `1.017 GB` 的 BF16 `lm_head`（仅 Draft head 一项额外消耗 `>3 GB`/verify 周期，在 40 GB 卡上既挤占 KV/Mamba 显存，又严重拖累每步耗时）。
2. **SM80 无原生 FP8 Tensor Core，Target 侧 ~85%+ 单步访存仍为 BF16**：
   - 路由专家权重虽为 NVFP4（`18.12 GB` / 256 experts，per-step 仅激活 `8/256 ≈ 0.566 GB`），但其余大权重（30 层 GDN `in_proj_qkvz`、10 层 QSA `qkv_proj`、40 层 `out_proj` / `shared_expert` / `hyper_connection` 以及 `[248320, 2048]` `lm_head`）均以 BF16 存储并读取。
   - **关键陷阱**：SM80 只能走 **W8A16 Marlin**（`fp8_marlin`，在线反量化为 FP16/BF16 计算）而非 Hopper/Blackwell 原生 FP8 Tensor Core，因此小矩阵（`out_proj`、`shared_expert`）受限于 Marlin persistent kernel 与锁同步开销，性能反而劣于 cuBLAS BF16——必须按算子实测严格筛选，不能一刀切全量化。
3. **QSA 稀疏注意力 Decode 的 SM80 Gather 额外访存**：
   - Qwen Sparse Attention（QSA）在 SM80 无 FA3 支持，SGLang 原回退路径在 Decode 每步每层需于 Python 侧按 `topk_indices` 分配连续临时 KV buffer，再从 paged pool 中 gather 拷贝后计算注意力，引入额外 HBM 读写与显存碎片。
4. **默认 `sleep_on_idle=True`**：
   - 空闲间隔后首请求存在唤醒/抖动延迟，生产桌面/单卡低延迟服务应显式开启 `--no-sleep-on-idle`。

---

## 2. SM80 L2-Cold 算子微基准与架构取舍

全部微基准通过 [`a100/test_qwen4_sm80_unit.py`](./test_qwen4_sm80_unit.py) 在 GPU0（每轮刷新 40 MB L2 cache）实测完成，据此决定每类算子的精确量化与内核策略：

### 2.1 选择性 FP8-Marlin（W8A16）vs cuBLAS BF16

| 算子 / 形状 (`N × K`) | 测试规模 | BF16 耗时 | FP8-Marlin 耗时 | 加速比 & 精度 (`cos`) | 最终决策 |
| --- | --- | ---: | ---: | --- | --- |
| `in_proj_qkvz` `[12288, 2048]`（30 层 GDN） | `M=1..16` | `66.6 µs` | **`46.1–48.1 µs`** (`gs=-1`) | **`1.40–1.47×`** (`0.99966`) | **采纳 `gs=-1`** |
| `in_proj_qkvz` `[12288, 2048]`（Prefill） | `M=2048` | `787.5 µs` | **`714.2 µs`** (`gs=-1`) | **`1.10×`**（`gs=128` 退化至 `1,108 µs`） | **采纳 `gs=-1` 兼顾 Prefill** |
| `qkv_proj` `[9216, 2048]`（10 层 QSA） | `M=1..16` | `50.2 µs` | **`37.9 µs`** (`gs=-1`) | **`1.32–1.35×`** (`0.99964`) | **采纳 `gs=-1`** |
| Target `lm_head` `[248320, 2048]` | `M=1..16` | `724.0 µs` | **`402.9 µs`** (`gs=128`) | **`1.80×`** (`0.99967`) | **采纳 `gs=128`** |
| `out_proj` / `shared_expert` | `M=1..16` | `24.6 µs` / `13.3, 10.2 µs` | `27.1 µs` / `26.6, 22.5 µs` | `0.91×` / `0.48×` | **淘汰，保持 BF16** |
| HyperConnection `hc_mix` | Decode | Triton TC **`32.8 µs`** | 标量 CUDA `43–60 µs` | Triton TC 胜出 | **保留原 Triton TC (`hc_fp8=0`)** |

### 2.2 MTP 草稿层 4-bit `nvfp4` 量化

草稿步只在 `M=1..16` 的 Decode 下执行且不参与 Target 最终校验（`Target Verify` 仍使用 `gs=128` 高精度 FP8-Marlin `lm_head` 保证分布无损），因此对带宽收益最大的 MTP 组件采用 **4-bit `nvfp4` W4A16 Marlin**：

- **私有 Draft `lm_head`（`[248320, 2048]`, `group_size=128`）**：
  - 独立与 Target 解耦（共享 `embed_tokens`，但 `lm_head` 不再绑定 Target BF16/FP8 权重）。
  - 体积由 ~1.0 GB 降至 **`286.1 MB`**，`M=1: 259.1 µs`、`M=4: 261.1 µs`（较 BF16 **`2.8×`**，`cos = 0.99543`）。
- **MTP 256 专家 MoE（`nvfp4`）**：
  - 权重显存 **`1.50 GiB → ~0.43 GiB`**（整个 MTP 模块最终仅占用 `1.58 GB` 显存）。
  - 复合输出精度 `cos = 0.985–0.987`（高于 `uint4b8` 的 `0.981`），`M=1: 134.1 µs`、`M=4: 174.1 µs`，支持 CUDA Graph 捕获。

### 2.3 QSA Direct Paged Sparse Decode（自研 SM80 CUDA 内核）

在 [`a100/sm80_qwen4_kernels.cu`](./sm80_qwen4_kernels.cu) 中实现 Split-KV + Combine 双阶段 CUDA 内核（`sm80_qsa_split_kv_kernel` + `sm80_qsa_combine_kernel`，由 `sm80_qsa_paged_decode` 与 Python 封装 `sm80_qsa_paged_sparse_decode` 调度）：

- 直接依据 `req_to_token` 页表与索引器输出的 `topk_indices` 从 paged `k_buffer` / `v_buffer` 读取 KV（`w2/s32` 向量化访问、`sh_q` 无 bank conflict 布局，按 `XTS_SM80_QSA_WARPS=2` 与 `XTS_SM80_QSA_TARGET_CTAS=64` 动态分拆 Split-K 并发），在单组内完成在线 Softmax 与 Combine，**彻底消除 Python 侧临时连续 gather 缓冲区与拷贝开销**，支持 CUDA Graph 捕获。
- **GPU0 `slen=4096` L2-Cold 单层实测**：
  - `B=1`：`286.7 → 143.4 µs`（**`2.00×`**，10 层累计节省 `1.43 ms/step`，`cos = 0.999997`）
  - `B=4`：`308.2 → 90.1 µs`（**`3.42×`**，10 层累计节省 `2.18 ms/step`）
  - `B=8`：`204.8 → 107.0 µs`（**`1.91×`**，10 层累计节省 `0.98 ms/step`）

---

## 3. 代码实现与 SGLang 幂等补丁（`XTS_QWEN4_SM80_OPT=1` 门控）

全部改动均严格隔离在 `a100/` 与环境变量开关 `XTS_QWEN4_SM80_OPT=1` 之下，不影响同机 `:8700`（DS41F）与 `:8800`（CPU 签名服务）：

- [`a100/sm80_qwen4_kernels.cu`](./sm80_qwen4_kernels.cu)：JIT CUDA 扩展源码，实现 `sm80_qsa_paged_decode` Split-KV 稀疏 Decode（及实验对照用 HC mix 内核）。
- [`a100/sm80_qwen4_opt.py`](./sm80_qwen4_opt.py)：
  - `quantize_linear_to_sm80_fp8_marlin` / `Sm80Fp8MarlinHybridLinearMethod`：Target 侧大投影与 `lm_head` 的原地 FP8-Marlin 转换；
  - `quantize_2d_to_nvfp4` / `install_sm80_w4_draft_lm_head` / `quantize_mtp_experts_sm80_w4_marlin` / `forward_sm80_mtp_marlin_moe`：私有 Draft `lm_head` 与 MTP 256 专家的 NVFP4 Marlin 量化与前向；
  - `quantize_qwen4_target_sm80`（实测应用 `{'dense_fp8': 40, 'lm_head_fp8': 1, 'hc_fp8': 0}`）与 `quantize_qwen4_mtp_sm80`（`{'dense_fp8': 1, 'mtp_experts_w4': 1, 'draft_head_w4': 1, 'hc_fp8': 0}`）；
  - `sm80_qsa_paged_sparse_decode`：带复用 `_QSA_PARTIAL_SCRATCH` 的 CUDA-Graph-safe QSA 分派。
- [`a100/patch_sglang_a100.py`](./patch_sglang_a100.py) 新增 5 项幂等 `PatchEntry`：
  1. `fused_moe_sm80_mtp_marlin`：在 `FusedMoE.forward` 中分派带有 `_xts_sm80_mtp_marlin` 标记的 MTP 专家至 Marlin NVFP4；
  2. `qwen4_exp_sm80_target_quant_hook`：在 `Qwen4Exp` 权重加载完成后、`finalize_fused_in_proj()` 前执行 Target 侧量化；
  3. `qwen4_exp_mtp_sm80_quant_and_private_head`：在 `Qwen4ExpForCausalLMMTP` 中拦截 `lm_head` 原始权重用于私有 NVFP4 Draft head，并在 `set_embed_and_head` / `set_lm_head_from_target` 中保护私有 Draft head 不被 Target head 覆盖；
  4. `qsa_sm80_direct_paged_decode`：在 `QwenSparseAttnBackend` 的 SM80 Decode 分支（FA3/TRTLLM 不可用时）路由至 `sm80_qsa_paged_sparse_decode`；
  5. `decode_cuda_graph_runner_ragged_defaults`：为 `DecodeCudaGraphRunner` 补充 `ragged_verify_mode: bool = False`、`capture_num_tokens = None` 类属性默认值，修复 `EAGLEDraftCudaGraphRunner` 等跳过基类 `__init__` 的子类在图捕获时的 `AttributeError`。
- [`a100/deploy_a100.py`](./deploy_a100.py)：将 `sm80_qwen4_kernels.cu` 与 `sm80_qwen4_opt.py` 注册进 `SGLANG_FILE_MAP`。
- [`a100/launch_a100_gpu0_aux.sh`](./launch_a100_gpu0_aux.sh)：默认启用 `XTS_QWEN4_SM80_OPT=1`、NEXTN MTP（`steps=3, topk=1, draft=4`）、`--mem-fraction-static 0.89`、`--max-mamba-cache-size 80`、`--no-sleep-on-idle`。

---

## 4. MTP 步数 A/B 实验与 40 GB 显存配平

在保持 `max_running_requests=16` 与 `~256K`（`261,760`）KV tokens 的目标下对两套 MTP 步数配置做 A/B 测试：

| 配置 | `NEXTN` 参数 | Mamba Cache (`max_mamba_cache_size`) | KV Cache 容量 | 状态 / 结论 |
| --- | --- | --- | --- | --- |
| **Config A（默认选定）** | `steps=3, topk=1, draft=4` | `80` 槽（`16 × (4+1)`，`4.52 GB`） | **`261,760` tokens**（Pool1 `5.00 GB` + Pool2 `0.50 GB`） | **通过**，`available_gpu_mem=4.63 GB` |
| **Config B（淘汰）** | `steps=4, topk=1, draft=5` | `96` 槽（`16 × (5+1)`，`5.51 GB`） | `251,008` tokens（跌破 256K） | **启动即报错淘汰**：QSA 限制 `speculative_num_draft_tokens <= compress_ratio (4)` |

### 最终选定配置（Config A, PID `409640`）GPU0 精确显存分布（40,960 MiB 总显存）
- Target 模型权重：`22.72 GB`（含 Target FP8-Marlin 优化）
- MTP Draft 模型权重：`1.58 GB`（含私有 `nvfp4` Draft head + 256 `nvfp4` 专家）
- Mamba Cache（80 槽）：`4.52 GB`（`conv_state 0.11 GB` + `ssm_state 2.37 GB` + `intermediate_ssm 1.99 GB` + `intermediate_conv 0.05 GB`）
- KV Cache（`261,760` tokens / `bfloat16`）：`5.50 GB`（`2.50+2.50 GB` + `0.25+0.25 GB`）
- 3 套 CUDA Graph（`bs=[1,2,3,4,5,6,7,8,10,12,14,16]`）：`0.36 GB`（Target Verify `0.33 GB` + Draft Decode `0.02 GB` + Draft Extend `0.01 GB`）
- 进程实占显存（`nvidia-smi`）：`37,496 / 40,960 MiB`，SGLang 启动报告可用余量 `available_gpu_mem = 4.63 GB`（`bs=8` 稳定运行且保留 Prefill 高水位缓冲）。

---

## 5. 端到端实测结果（GPU0 `:8701` 同环境对比）

### 5.1 标准吞吐基准（[`a100/bench_qwen4_gpu0.py`](./bench_qwen4_gpu0.py)）

| 指标 | 优化前 (`baseline`) | 优化后 (`opt`, Config A 默认参数) | 提升幅度 |
| --- | ---: | ---: | ---: |
| Prefill ~1K（`818` tok, cold） | `4,653.8 tok/s` (`0.176 s`) | `4,456.6 tok/s` (`0.184 s`) | `-4.2%` |
| Prefill ~4K（`3031` vs `3041` tok, cold） | `9,924.7 tok/s` (`0.305 s`) | **`10,144.6 tok/s`** (`0.300 s`) | **`+2.2%`** |
| Decode `bs=1`（`TPOT`） | `114.65 tok/s` (`8.72 ms`) | **`179.05 tok/s`**（`5.58 ms`；同配置 `cfgA` 轮测达 **`195.94 tok/s`** / `5.10 ms`） | **`+56.2%`**（`+70.9%`） |
| Decode `bs=2` | `108.54/流` / `217.07 agg` | **`166.52/流`** / **`324.49 agg`** | **`+49.5%`** |
| Decode `bs=4` | `102.90/流` / `411.57 agg` | **`143.94/流`** / **`542.68 agg`** | **`+31.9%`** |
| Decode `bs=8`（`TPOT`） | `91.91/流` / `732.60 agg` (`10.88 ms`) | **`126.75/流`** / **`980.84 agg`** (`7.89 ms`) | **`+33.9%`** |

### 5.2 真实场景端到端与质量校验（[`a100/bench_qwen4_e2e.py`](./bench_qwen4_e2e.py)）

| 测试项 | 优化前 (`e2e_baseline`) | 优化后 (`e2e_opt`) | 提升 / 校验结果 |
| --- | ---: | ---: | --- |
| 单流 Code（Python ThreadSafe LRU） | `111.67 tok/s` | **`210.77 tok/s`**（`cfgA` 轮 `219.74`） | **`+88.7%`** |
| 单流中文解释（4 要点） | `113.82 tok/s` | **`191.06 tok/s`** | **`+67.9%`** |
| 单流 Math 计算 | `113.53 tok/s` | **`239.38 tok/s`**（`cfgA` 轮 `241.51`） | **`+110.9%`** |
| 并发 `bs=2` / `bs=4` / `bs=8` | `216.58` / `414.01` / `743.51 agg` | `318.54` / `534.77` / **`980.65 agg`** | `+47.1%` / `+29.2%` / **`+31.9%`** |
| 长上下文 Needle Prefill（`~6.3K` tok） | `14,089.0 tok/s` (`0.4473 s`) | **`12,617.1 tok/s`** (`0.4994 s`) | `-10.4%`，准确召回 `108/40/1555` |
| 随机采样（`T=1.0, top_k=20, top_p=0.95`） | `112.85 tok/s` (`ttft=0.0948 s`) | **`195.48 tok/s`** (`ttft=0.107 s`) | **`+73.2%`** |
| Thinking ON（`enable_thinking=True`） | `114.71 tok/s` | **`223.09 tok/s`**（`cfgA` 轮 `227.08`） | **`+94.5%`** |
| Thinking OFF（`enable_thinking=False`） | `reasoning_len=37` | `reasoning_len=0, text="1161"` | `think_off_ok: true` |
| Vision 视觉塔图文输入 | `" red"` (`ttft=0.1229 s`) | `" red"` (`ttft=0.127 s`) | `vision_ok: true` |
| `checks` 全部 6 项质量检查 | `5/6` | **`6/6 true`** | 全部通过（MTP `accept len 2.03–3.12`） |

---

## 6. 部署与复现命令

```bash
# 1. 增量同步 a100/ 至远端 SGLang 并检查 59 项幂等补丁
python3 a100/deploy_a100.py --apply-patches
python3 a100/deploy_a100.py --check

# 2. 启动单卡 GPU0 (:8701) Qwen4-35B-A3B 优化实例（自动开启 XTS_QWEN4_SM80_OPT=1）
bash ~/lvllm/xiaotu-sglang/a100/launch_a100_gpu0_aux.sh restart
bash ~/lvllm/xiaotu-sglang/a100/launch_a100_gpu0_aux.sh status

# 3. 分别执行吞吐基准与完整 E2E 校验（HTTP 客户端不占用 GPU）
KEY=$(cat /home/user/lvllm/gateway/upstream.key)
CUDA_VISIBLE_DEVICES="" python3 ~/lvllm/xiaotu-sglang/a100/bench_qwen4_gpu0.py "http://127.0.0.1:8701" "$KEY"
CUDA_VISIBLE_DEVICES="" python3 ~/lvllm/xiaotu-sglang/a100/bench_qwen4_e2e.py --out ~/lvllm/xiaotu-sglang/e2e_qwen4_opt.json
```

---

## 7. `4 × 256K = 1,048,576`（`1M`）FP8 KV Cache 扩容与 4 并发排队配置

为在单张 A100 40GB 上提供 **4 路满配 `256K` 上下文并行（`max_total_tokens = 1,048,576`，每条最长 `262,144`，超出 4 路自动排队）** 同时不牺牲 MTP 单流速度，我们在 SM80 QSA 上进一步实现了**原生 FP8 KV（`fp8_e4m3` / `fp8_e5m2`）支持**。

### 7.1 内核与 SGLang 补丁改动
1. **[`a100/sm80_qwen4_kernels.cu`](./sm80_qwen4_kernels.cu) & [`a100/sm80_qwen4_opt.py`](./sm80_qwen4_opt.py)**：
   - 新增 `e5m2_u8_to_f32`，并将 `sm80_qsa_split_kv_kernel` 模板化扩展为 `KV_MODE = 0`（BF16 `float4`）/ `1`（FP8 E4M3FN `uint2` 8 字节向量读 + `e4m3fn_u8_to_f32`）/ `2`（FP8 E5M2 `uint2` + `e5m2_u8_to_f32`），按 `k_buffer.dtype` 自动分派。
   - GPU0 `slen=4096` 单元测试对比去量化 BF16 参考：**`fp8_e4m3` 与 `fp8_e5m2` 在 `B=1/4/8` 均达到 `cos_vs_deq = 1.000000, max_diff = 0.00000`**（L2-cold `w2/s32` 耗时：`B=1 172.0 µs`、`B=4 189.4 µs`、`B=8 180.2 µs`，其中 `B=8` 快于 BF16 的 `274.9 µs`）。
2. **[`a100/patch_sglang_a100.py`](./patch_sglang_a100.py)**：
   - 新增幂等补丁 `qsa_sm80_fp8_kv_chunk_prefill`：当分块 Prefill（`prefix_lens > 0`）或 RadixCache 命中复用池内缓存 KV 时，在进入 Triton `sparse_gqa_fwd_interface_triton_ck` 前将池内 FP8 K/V 转为 `q.dtype`。
3. **[`a100/launch_a100_gpu0_aux.sh`](./launch_a100_gpu0_aux.sh)**（当前默认配置）：
   - `--kv-cache-dtype fp8_e4m3`、`--mem-fraction-static 0.962`、`--context-length 262144`、`--max-total-tokens 1048576`、`--chunked-prefill-size 4096`、`--max-running-requests 4`、`--max-mamba-cache-size 20`。

### 7.2 `4 × 256K` FP8 KV 精确显存分布（`:8701` `PID 443490`）
- **KV Cache（`torch.float8_e4m3fn`, `1,048,576` tokens）**：Target `5.00 + 5.00 GB` + MTP `0.50 + 0.50 GB` = **`11.00 GB`**
- **Mamba Cache（`20` 槽，`4` 并发 × `5` 槽）**：`conv 0.03` + `ssm 0.62` + `intermediate_ssm 0.59` + `intermediate_conv 0.01` = **`1.25 GB`**
- **CUDA Graph（`bs=[1,2,3,4]`）**：`0.14 GB`
- **启动后余量**：`available_gpu_mem = 2.06 GB`（`nvidia-smi` 总占用 `39,734 / 40,960 MiB`）

### 7.3 `4 × 256K` FP8 KV 实测吞吐、排队与万字多块校验
- **吞吐基准（[`bench_qwen4_gpu0.py`](./bench_qwen4_gpu0.py) & [`bench_qwen4_e2e.py`](./bench_qwen4_e2e.py)）**：
  - Prefill：`1024 (822 tok)` `4,875.9 tok/s`；`4096 (3031 tok)` `9,882.1 tok/s`；`6.3K Needle`（2-chunk `4096+`）`11,556.9 tok/s`；
  - 单流 Decode：`bench_qwen4_gpu0` `bs=1` `162.00 tok/s`；E2E Code `190.56`、中文 `168.25`、Math `222.84`、随机采样 `205.31`、Thinking ON `207.14 tok/s`；
  - 并发 & 排队：`bs=2` `314.96` / E2E `295.81 agg`；`bs=4`（满并发）`144.82/流` / **`559.08 agg`**（`TPOT 6.90 ms`，E2E `514.48 agg`）；`bs=8` 压测在日志中严格保持 `#running-req: 4, #queue-req: 4` 并逐步排空，全部 8 条顺利完成（`887.52 agg`）；
  - E2E 校验集：`checks` **6/6 `true`**（`math_ok` / `needle_ok` / `stochastic_ok` / `think_on_ok` / `think_off_ok` / `vision_ok`）。
- **`17.2K` 5-Chunk 多块 Prefill + RadixCache FP8 前缀命中专项测试**：
  - 首轮冷启动（`ptok = 17,278`，跨 5 个 `4096` Chunk）：`1.605 s`（`10,766.6 tok/s`），精确召回 `'DOC-REF-82a5ba32-42917'`；
  - 次轮同前缀提问（`ptok = 17,278`）：日志命中 `#cached-token: 17216`（`99.6%` RadixCache 命中），耗时降至 **`0.365 s`**，精确召回文档编号与 `108` SMs。
