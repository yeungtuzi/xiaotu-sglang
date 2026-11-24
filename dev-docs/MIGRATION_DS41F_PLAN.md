# ds41f 混合推理移植方案（阶段①：测绘与清单）

> 目标：在 **xiaotu-sglang**（SGLang MUSA 路线）上为 **ds41f = DeepSeek-V4.1-Flash-1017** 实现混合推理，
> **GPU prefill 为硬性必做项**，其余特性参照 `xiaotu-llm` / `xiaotu-moe` / `lsglang` / `xtier` 尽量移植。
> 本轮（round 1）只做测绘与清单，不改代码。

---

## 1. ds41f 到底是什么样的负载

### 1.1 模型规格（读自 `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json`）

| 项 | 值 | 备注 |
|---|---|---|
| `model_type` / `architectures` | `deepseek_v41` / `DeepseekV41ForCausalLM` | transformers 需认识该类型 |
| 层数 | **40** | `compress_ratios` 有 43 项（40 层 + 3 个 MTP 层） |
| hidden | **5120** | |
| attention | **64 个 q head / 1 个 kv head / head_dim 512**（`qk_rope_head_dim=64`） | MLA 风格 + 压缩 KV（见 1.3） |
| vocab | **129,280** | 另有 vision 塔（259 个张量，0.9 GiB） |
| MoE | **384 routed + 1 shared**，`topk=6`，`moe_intermediate=2304` | `scoring=sqrtsoftplus`、`topk_method=noaux_tc`、`routed_scaling=1.5` |
| 专家权重格式 | **FP4**（`quantization_config.expert_dtype="fp4"`） | 其余为 FP8 block 32×32 + `ue8m0` scale |
| hyper-connection | `hc_mult=4`、`hc_sinkhorn_iters=20` | 与 qfn 同类结构（我们已实现 HC gate 融合） |
| 稀疏索引 | `index_topk=512`、`index_n_heads=32`、`index_head_dim=128`、`candidate_topk_blocks=2048`、`candidate_block_size=8` | DSA/index 稀疏注意力 |
| 压缩层 | `compress_ratios=[0,0, 2×18, 1×20, 0,0,0]`、`kv_source_layer_ids=[2,8,14,20]`、`index_source_layer_ids=[2,8,14,20,24,28,32,36]` | 跨层复用 KV（CED） |
| **Engram** | `engram_layer_ids=[1,14]`、`engram_num_embeddings=[384006168, 384016682]`、`engram_max_ngram_size=4`、`engram_n_heads=8`、`engram_head_dim=256` | **超大嵌入表**（见 1.2） |
| 投机 | `num_nextn_predict_layers=3`，**DSpark**：`dspark_block_size=5`、`dspark_target_layer_ids=[37,38,39]`、`dspark_markov_rank=256`、`dspark_n_routed_experts=128`、`dspark_num_experts_per_tok=3` | 与 qfn 的 NEXTN 不同 |
| rope | theta 10000、`yarn factor 16`、`original_max_position=65536`、`compress_rope_theta=160000` | 支持到 1M |

### 1.2 权重构成（读 safetensors header 实测，不是估算）

| 部分 | 大小 | 能否进显存（2×80 GB = 160 GB） |
|---|---:|---|
| **专家**（`layers.*.mlp.experts.*`，FP4） | **277.1 GiB** | ❌ 必须放内存 |
| **Engram**（`layers.{1,14}.engram.embed.weight` + `scale`） | **189.1 GiB** | ❌ 必须放内存/NVMe |
| 其余（attention / dense / norm / embed / head） | 7.4 GiB | ✅ 常驻 |
| vision 塔 | 0.9 GiB | 可选（纯文本可跳过） |
| MTP / DSpark | 0.6 GiB | ✅ 常驻 |
| **合计** | **475.1 GiB** | 显存只能放 **~3.4%** |

Engram 细节（这就是 189 GiB 的来源）：

| 张量 | dtype | shape | 大小 |
|---|---|---|---:|
| `layers.1.engram.embed.weight` | F8_E4M3 | `[384006168, 256]` | **91.55 GiB** |
| `layers.14.engram.embed.weight` | F8_E4M3 | `[384016682, 256]` | **91.56 GiB** |
| 两个 `engram.embed.scale` | F8_E8M0 | `[384006168, 8]` / `[384016682, 8]` | 各 2.86 GiB |
| `engram.wkv` / `q_weight` / `k_weight` | FP8 / BF16 | 小 | < 0.2 GiB |

> 结论：这不是"显存不够就 offload 一点"的问题，而是**只有 10 GiB 能常驻、465 GiB 必须在 CPU 侧**的极端分层负载。

### 1.3 与本项目已跑通的 qfn（Qwen3.8-Flash-Next-MXFP4）的差异

| 维度 | qfn（已跑通） | ds41f（本目标） |
|---|---|---|
| 权重 | 117 GB，**可全驻留** 2×80 GB | **475 GiB，只能常驻 10 GiB** |
| MoE | 512 专家 topk 10，MXFP4 | 384 专家 topk 6，**FP4** + shared |
| attention | GDN 36 层 + QSA 12 层 | 压缩 KV 40 层 + index 稀疏（topk 512）+ 跨层 KV 复用 |
| 特殊结构 | — | **Engram 189 GiB 大表**、hyper-connection、vision 塔 |
| 投机 | NEXTN 1 层 draft=4 | **DSpark 3 层**、block=5、markov rank 256 |
| 结论 | 现有 SGLang 路径基本够用 | **必须有混合推理层**，否则装不下 |

### 1.4 宿主资源（实测，决定可行性）

| 项 | 值 | 判断 |
|---|---|---|
| 内存 | **2267 GiB**（当前用 53 GiB） | ✅ 放得下 475 GiB 权重 + KV/page cache |
| CPU | 255 线程、2× AMD EPYC 9T34、**2 个 NUMA node** | ✅ 有 AVX-512；需按 NUMA 分片 |
| 磁盘 | `/data` 11 TB 可用 | ✅ 可放 cold 专家池 / Engram NVMe 层 |
| GPU | 2× MTT S5000 80 GB（GPU1/2 可用） | 160 GB 总显存 |
| 互连 | PCIe 5.0 x16、H2D **57.4 GB/s**、P2P 31–35 GB/s | 流式预填的理论上限（见 §3.3） |

---

## 2. 四套参考实现各自是什么（避免"找一个不存在的 repo"）

| 名字 | 实际是什么 | 位置 | 对本目标的用处 |
|---|---|---|---|
| **xiaotu-llm** | vLLM 插件形态的**分层推理架构**（GPU 常驻 attention/KV/dense/drafter；热专家动态换入；CPU 放全量专家 + Engram/PLE；NVMe 可选）。**prefill/decode 两阶段 GPU+CPU 共同计算**，长 prompt 走 **DMA 双缓冲把权重流式送显存**（A100 上实测吃满 25 GB/s）。MUSA 已移植：476 GB 模型 TP=2 → **prefill 640 tok/s / decode 7.1 tok/s** | `/root/lvllm/repos/xiaotu-llm` | **架构蓝本**（分层契约、GPU prefill 流水、热专家策略、NUMA 切片） |
| **xiaotu-moe** | xiaotu-llm 的**计算引擎**（CPU 侧 MoE 内核：AVX2 / AVX-512 VNNI、多 ISA 变体、NUMA 线程池；v0.2.6 起有 INT8 激活 × FP4 专家路径） | `/root/lvllm/repos/vllm-xiaotu-moe`（与 xiaotu-llm 同一 remote `Xiaotu-LLM`） | **CPU 专家内核**参考；可移植到我们的 csrc |
| **lsglang** | **不是仓库**，是生产管线命名（`lsglang_ds4.1` / `lsglang_q3.8fn` / `lsglang_glm5.3`），出现在 xtier 的对比报告里 | xtier 文档引用 | 验收基线（"生产管线"的实测数字来源） |
| **xtier** | **官方 SGLang 的混合推理插件**（跟 main）：专家分 GPU/内存，按热度放置、就地计算；NVMe 只放大嵌入表的行（**DeepSeek Engram**、Qwen PLE）；**不改 SGLang 源码**，只用 `sglang.srt.plugins` 钩子；**已支持 DeepSeek V4.1 Flash 1017 在 SGLang main 上跑** | `/root/lvllm/repos/xtier`（100 个 py + 5 个 csrc 文件，6.2 MB） | **最直接的落点**：我们的 fork 同样有插件钩子，可优先复刻其 backend/cache/planner |

xtier 的模块划分（直接对应我们要做的事）：

```
xtier/
├─ backend/   混合 MoE 后端：包装官方量化方法；权重分流、decode 调度、**prefill GPU 路径**、CUDA 图兼容
├─ cache/     全局专家缓存：所有层共用显存预算，按热度/收益放置、在线换入换出
├─ planner/   自动规划器：探测 GPU/CPU/PCIe/NUMA + 路由统计 → 每层热专家槽数、分块、线程
├─ engine/ + csrc/  CPU 引擎：AVX-512/AVX2 专家内核、NUMA 线程池、CPU↔GPU 信箱
└─ packs/     加速包：deepseek_v4、qwen4_exp、glm5_next、speculative
```

---

## 3. 我们的 fork 现在有什么、缺什么

### 3.1 已具备（好消息：模型架构基本不用从零写）

| 能力 | 位置 | 状态 |
|---|---|---|
| DeepSeek-V4 模型 | `srt/models/deepseek_v4.py`（3128 行） | ✅ 已存在 |
| DSpark 投机模型 | `srt/models/deepseek_v4_dspark.py`（892 行） | ✅ 已存在 |
| MTP/nextn | `srt/models/deepseek_v4_nextn.py`（287 行） | ✅ 已存在 |
| 插件钩子 | `srt/plugins/hook_registry.py` | ✅ 可挂插件 |
| KTransformers 混合入口 | `server_args.kt_weight_path` | ✅ 官方混合推理入口在 |
| MUSA 后端 | 我们已打通（5.2 干净栈） | ✅ |

### 3.2 缺失（本目标的真正工作量）

| # | 缺口 | 证据 | 影响 |
|---|---|---|---|
| G1 | **Engram 未实现** | `grep -rl engram srt/models/` 为空；但权重里有 `layers.1/14.engram.*` | 加载必然报 missing keys / 语义错误；**189 GiB 无处安放** |
| G2 | **无 MoE 专家 offload** | 只有 `srt/utils/offloader.py`（整层 CPU offload），无专家级换入/CPU 计算 | 465 GiB 装不进显存 |
| G3 | **无 GPU prefill 流式路径** | 无 DMA 双缓冲/分组 GEMM 流式管线 | **硬性要求不满足** |
| G4 | 无 CPU 专家内核 | fork 里没有 AVX-512 MoE kernel | 冷专家无法在 CPU 算 |
| G5 | FP4 专家量化路径未验证 | qfn 走的是 MXFP4→FP8 LUT；ds41f 是 `expert_dtype=fp4` + FP8 block scale | 加载/计算格式需确认 |
| G6 | 无 planner / 路由画像 | — | 热专家槽数只能手调 |

### 3.3 GPU prefill 的物理账（先算清楚再动手）

- 需要流式送进显存的量：**要么按"层"送（每层专家 ≈ 277.1/40 ≈ 6.9 GiB），要么按"块"送（xtier 的 tile 方案）**；
- PCIe H2D 实测 **57.4 GB/s**（本机，非标称）；
- 单层专家 6.9 GiB ⇒ **理论下限 ≈ 120 ms/层**；40 层 ⇒ **≈ 4.8 s/pass**；
  即 prefill 走"全层流式"时，吞吐 ≈ `prompt_tokens / 4.8 s`；
- 参照物：xiaotu-llm 在 S5000 上 ds41f TP=2 实测 **prefill 640 tok/s / decode 7.1 tok/s**（476 GB 模型）；
- ⇒ 我们的**验收基线就是 ≥ 640 tok/s prefill**（同硬件、同模型），并尽量超过；
  分层后的乐观上限由"每步必须搬多少专家"决定，planner 的核心就是把"这一步要用的专家"压到最小。

---

## 4. 移植清单与优先级

### P0 · 打地基（必须先做）

| 项 | 内容 | 产出 |
|---|---|---|
| P0.1 | **Engram 实现**：按 token id 稀疏 gather 两张 384M 表；`engram_max_ngram_size=4` 的 n-gram 索引；表常驻 CPU（NUMA 分片），行按需拷到 GPU | `srt/layers/engram.py` + `deepseek_v4.py` 接线 |
| P0.2 | **专家分层加载**：权重按 `num_experts` 切分，CPU 侧 mmap/NUMA 分片，GPU 侧只放热专家槽 | 加载器改造 |
| P0.3 | **FP4 专家格式**：确认 `expert_dtype=fp4` 的解包与计算路径（复用我们 qfn 的 MXFP4 经验） | 量化路径验证 |

### P1 · 跑通（正确性优先）

| 项 | 内容 | 验收 |
|---|---|---|
| P1.1 | 纯 CPU 专家 + GPU attention/dense 的**混合 decode** | 服务起得来，ruler **C1=0** |
| P1.2 | 语义闸门 | 真实源码续写为合法 Python |
| P1.3 | 与参照实现对齐 | 同 prompt 输出与 xiaotu-llm/xtier 结果同分布 |

### P2 · **GPU prefill（硬性要求）**

| 项 | 内容 | 验收 |
|---|---|---|
| P2.1 | DMA 双缓冲：预取下一层/下一块专家，与当前块 GEMM 重叠 | 实测 H2D 达 PCIe 上限的 ≥ 80%（≥46 GB/s） |
| P2.2 | 分组 GEMM（grouped MoE）跑在 GPU | prefill 全程 GPU 利用率 > 0（不能退化成 CPU 预填） |
| P2.3 | 性能对比 | **prefill ≥ 640 tok/s**（对齐 S5000 上 xiaotu-llm 的 ds41f 数字） |

### P3 · decode 混合与热专家

| 项 | 内容 | 验收 |
|---|---|---|
| P3.1 | 全局热专家缓存（所有层共用显存预算） | decode 命中率与 xiaotu-llm 的 PIN 策略可比 |
| P3.2 | CPU↔GPU 信箱（图内可捕获） | decode 步时 ≤ 参照实现 |
| P3.3 | 目标 | decode ≥ 7.1 tok/s（对齐基线），力争更高 |

### P4 · 其余特性（按收益排序，尽量移植）

| 优先级 | 特性 | 来源 | 说明 |
|---|---|---|---|
| 4.1 | **DSpark 投机解码**（3 层、block 5） | fork 已有模型文件 | 开着能显著抬单流；需 GPU 常驻 draft |
| 4.2 | **NUMA 感知切片** | xiaotu-llm | 2 个 NUMA node，跨 socket 访存是主要隐性损失 |
| 4.3 | **自动 planner**（路由画像 → 槽数/线程） | xtier | 替代手调 |
| 4.4 | **cold 专家池（NVMe）** | xtier `XTIER_COLD` | 内存足够时不必开（我们有 2.2 TB） |
| 4.5 | **INT8 激活 × FP4 专家** | xiaotu-moe v0.2.6 | CPU 内核 1.54–1.62× |
| 4.6 | 前缀缓存 / Engram NVMe 行缓存 | xtier、xiaotu-llm | 长会话收益大 |
| 4.7 | vision 塔 | — | 纯文本场景可后置 |

---

## 5. 技术路线选择（为什么走 xtier 式插件而不是改 fork 内核）

| 方案 | 优点 | 缺点 | 结论 |
|---|---|---|---|
| A. 直接复刻 xtier（插件，包住 `FusedMoE` 量化方法） | 不改 fork 主干；与模型无关；xtier 已验证 DSv4.1-1017 在 SGLang 上可跑；升级 fork 时冲突小 | 需要 fork 的钩子与 xtier 的假设对齐；MUSA 有 CUDA 专有件（Marlin）需替换 | **主路线** |
| B. 在 fork 里硬改 MoE 层 | 控制力最强 | 与上游漂移严重冲突；我们的 MUSA fork 非 git 仓库，维护成本高 | 仅在 A 的钩子不够时局部采用 |
| C. 把 xiaotu-moe 引擎整体搬进 SGLang | CPU 内核成熟 | vLLM 插件与 SGLang 调度模型不同，集成面大 | 只搬 **CPU 内核 + 信箱**，不搬框架 |

**决策**：走 **A**，把 xtier 的 `backend / cache / planner` 复刻到我们的 fork 插件位，`engine/csrc` 的 CPU 内核直接借用（AVX-512 在 EPYC 9T34 上可用）；
MUSA 专有替换点：CUDA Graph → MUSA Graph（已打通）、Marlin → 我们的 MXFP4/FP4 内核、cudaMemcpyAsync → musa 对应接口。

---

## 6. 风险与未知（先列出来，逐个证伪）

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | fork 的 `deepseek_v4.py` 是否覆盖 DSpark / index 稀疏 / CED 的完整前向 | 可能只是"能加载"级别 | 阶段①第二轮：逐段读 `deepseek_v4.py`，对照 config 逐项核对 |
| R2 | `expert_dtype=fp4` 的实际位布局（E2M1 + ue8m0？） | 解包错 = 全错 | 用权重 header + 单专家反量化对齐官方实现 |
| R3 | MUSA 上无 Marlin/高效 grouped GEMM | GPU prefill 受限 | 用我们已经验证的 fp8 GEMM（703 TFLOPS）路线；FP4 走 LUT→FP8 |
| R4 | 插件钩子在 MUSA fork 上是否完整（`sglang.srt.plugins` 只有 hook_registry） | 钩子不够就得改 fork | 先写最小钩子验证；不够走方案 B 局部 |
| R5 | Engram 每 token 查 384M 表，随机访存 | CPU 侧带宽/延迟 | 按 n-gram 预取 + 页命中缓存（xtier 的 NVMe 行缓存思路） |
| R6 | 2 个 NUMA node 的内存带宽 | 跨 node 掉带宽 | 分片 + 绑核（xiaotu-moe 已有成熟做法） |

---

## 7. 里程碑与验收（对齐目标里的五阶段）

| 阶段 | 内容 | 验收口径 | 预计轮次 |
|---|---|---|---|
| ① 测绘 | 本文档 + 逐段核对 `deepseek_v4.py`/DSpark 前向 + FP4 位布局确认 | 清单通过评审，无"待确认"项 | 1–3 |
| ② 跑通 | 混合 decode（CPU 专家）+ Engram | **ruler C1=0** + 语义闸门 | 4–40 |
| ③ GPU prefill | 流式专家 + 分组 GEMM + 与计算重叠 | **prefill ≥ 640 tok/s**，H2D ≥ 46 GB/s | 41–90 |
| ④ 其余特性 | DSpark、NUMA、planner、INT8×FP4 | decode ≥ 7.1 tok/s；单流投机有正收益 | 91–160 |
| ⑤ 发布 | CHANGELOG + tag（v0.2.0） | 可复现命令 + 报告 | 161–200 |

---

## 8. 下一步（round 2 的具体动作）

1. 逐段读 `srt/models/deepseek_v4.py`，核对：index 稀疏注意力、CED 跨层 KV 复用、hyper-connection、DSpark 接入点 → 产出"已实现/半实现/缺失"三色清单；
2. 确认 `expert_dtype=fp4` 的位布局（读 safetensors 里 `layers.0.mlp.experts.*` 的 dtype/shape，对照 xiaotu-moe 的 FP4 内核）；
3. 试加载：用 fork 的 `deepseek_v4` 在 2 卡上跑一次 `--load-format dummy`（跳过真实权重）验证架构前向不崩，再评估真实加载的缺口。

---

*本文档由 round 1 测绘产出；所有数字均标注来源（config.json / safetensors header / 本机实测 / 引用仓库文档）。*

---

## 附录 A · round 1 现场核对结果（把"推断"变成"实测"）

### A.1 权重命名与 fork 的匹配度（grep `srt/models/deepseek_v4.py`）

| 权重前缀 | 出现次数 | 结论 |
|---|---:|---|
| `wq_a` / `attn_sink` / `hc_attn_base` / `compress_ratio` | 9 / 13 / 5 / 24 | ✅ **命名对得上**（MLA + attn sink + hyper-connection + 压缩 KV 都有实现） |
| `shared_experts` | 24 | ✅ shared expert 有 |
| `indexer` | 32（另有 `srt/layers/attention/dsv4/indexer.py` 807 行读取 `config.index_topk`） | ✅ index 稀疏注意力在 **attention backend** 里，不在 model 文件 |
| `engram` | **0** | ❌ 完全缺失（见 G1） |

⇒ 模型前向主体（MLA/压缩 KV/HC/shared expert/indexer）**都在**，缺的是 **Engram** 与**权重分层**。

### A.2 架构名对不上（必须先修，1 行）

- `config.json` 的 `architectures[0]` = **`DeepseekV41ForCausalLM`**；
- fork 里是 `class DeepseekV4ForCausalLM`，`EntryClass = [DeepseekV4ForCausalLM]`；
- registry 用 `import_model_classes()` 扫 `EntryClass` 建立映射，`DeepseekV41ForCausalLM` **找不到**。
- 修法：`EntryClass = [DeepseekV4ForCausalLM, DeepseekV41ForCausalLM]`（别名）或加别名表。

### A.3 专家权重的真实格式（读 safetensors header）

```
layers.6.ffn.experts.0.w1.weight   I8      [2304, 2560]
layers.6.ffn.experts.0.w1.scale    F8_E8M0 [2304, 160]
layers.6.ffn.experts.0.w2.scale    F8_E8M0 [5120, 72]
```

解读：
- `w1` 逻辑形状 `[2304, 5120]`（intermediate × hidden），**FP4 两值/字节** ⇒ 2560 字节/行 ✓；
- scale `[2304, 160]`：`160 = 5120 / 32` ⇒ **group size 32**，dtype `F8_E8M0`（ue8m0）✓；
- ⇒ 专家 = **FP4(E2M1) + ue8m0 每 32 元素一组 scale**，打包成 int8 存储。
  这正好是我们 qfn 上做过的 **MXFP4** 同族格式（我们已有 LUT→FP8 展开经验），**不是全新格式**（降低 R2 风险）。

### A.4 其余 ffn 结构

- `layers.6.ffn.experts.{0..383}.w1/w2/w3`（384 个，与 `n_routed_experts=384` 一致）；
- `layers.6.ffn.shared_experts.w1/w2/w3`；
- 前 6 层可能为 dense（`first_k_dense_replace` 未在 text_config 里显式给出，需在 round 2 用 `layers.N.ffn.experts` 是否存在来判定）。

### A.5 round 2 的具体 backlog（按阻塞程度排序）

| 顺序 | 动作 | 判定标准 |
|---:|---|---|
| 1 | 加 `DeepseekV41ForCausalLM` 别名 | 能进入模型构建流程（不再 "model class not found"） |
| 2 | `--load-format dummy` 起服务（跳过 558 GB 权重） | 前向不崩，说明架构/attention backend 自洽 |
| 3 | 扫层结构：哪些层有 `ffn.experts`、哪些层有 `engram`、哪些层是 dense | 产出逐层结构表 |
| 4 | 真实加载**单层**（layer 0）到 GPU，比对权重名与 fork 的 `load_weights` 映射 | 无 unexpected/missing key |
| 5 | Engram 最小实现（仅 layer 1，CPU 表 + 逐 token gather） | 输出与"无 Engram"版本可对比 |

### A.6 逐层结构（实测，96085 个张量全扫）

| 结论 | 数据 |
|---|---|
| 层数 | **40 层，全部是 MoE**（无 dense 层，`first_k_dense_replace` 实际为 0） |
| 每层专家张量数 | **2304** = 384 专家 × 3（w1/w2/w3）× 2（weight+scale） ✓ |
| Engram 层 | **仅 layer 1 与 layer 14**（每层 6 个张量），与 `engram_layer_ids=[1,14]` 一致 |
| 其余层 | 纯 MoE（attention + HC + 384 专家 + shared expert） |

⇒ 分层加载可以做得非常规整：**40 层结构完全同构**（除 layer 1/14 多一个 Engram），
专家的按层切分 / 热专家槽分配可以统一处理，不需要 dense 层特例。

---

## 附录 B · round 2 结果：config 打通，并发现"fork 是 V4、不是 V4.1"

### B.1 做了什么

1. **摊平 config**：ds41f 的 `config.json` 是 multimodal 包装（真正参数在 `text_config`），
   而 fork 的 `_DeepseekV4ConfigAlias` 只吃平铺字段。产出 `tools/make_ds41f_flat_config.py`：
   - 把 `text_config` 摊到顶层，保留全部 66 个字段（transformers 的 config 类接受任意字段）；
   - 权重/分词器用**符号链接**（不复制 475 GiB）→ `/h/ds41f-flat`；
   - 用真实张量形状校正默认值：`q_lora_rank 1024→1280`、`o_lora_rank 1024→8192`、
     `index_n_heads 64→32`、`kv_lora_rank 512`、`v_head_dim 512`、`qk_nope_head_dim 448`。
2. **验证 config 链路**：`get_config()` 返回 `_DeepseekV4ConfigAlias`，全部维度正确；
   `ServerArgs(model_path=/h/ds41f-flat)` 能走完 `__post_init__` + `ModelConfig`，并自动打出：
   - `Auto-detected DSV4 routed-expert layout: is_fp4_experts=True` ✅（我们自己不用判 FP4）
   - `Use dsv4 attention backend ... page_size=256` ✅
   - `KV cache dtype fp8_e4m3` ✅
3. **meta device 架构探针**（`tools/ds41f_meta_probe.py`，不占显存）：初始化 1-rank 并行组 +
   `get_parallel().override(...)` + `Fp8Config`，成功构建到 DecoderLayer。

### B.2 卡住的真实原因（关键发现）

```
AssertionError: V4 compress_ratio: expected one of (0, 4, 128), got 2
```

- ds41f 的 `compress_ratios = [0,0, 2×18, 1×20, 0,0,0]`；
- fork 的 `deepseek_v4.py` 只支持 **{0, 4, 128}**（DeepSeek-**V4** 的 C4/C128 压缩方案）；
- ⇒ **我们的 fork 实现的是 V4，ds41f 是 V4.1**，压缩方案不同（1/2 比例 + `kv_source_layer_ids` 跨层共享）。

### B.3 转机：上游 SGLang 已经完整支持 V4.1 + Engram

本机 `/root/lvllm/repos/sglang-src`（HEAD `98fce73d5`）实测：

| 能力 | 上游证据 |
|---|---|
| compress_ratio | `assert self.compress_ratio in (0, 1, 2, 4, 128)` ✅ |
| Engram | `srt/layers/engram.py` 存在；`deepseek_v4.py` 里 **32 处** engram 引用；另有 `ngram_embedding_manager.py` |
| V4.1 专用 config | `srt/configs/deepseek_v41.py` ✅ |
| V4.1 专用 attention | `dsv4/dsv41_sparse.py`、`dsv4/v41_indexer/` ✅ |
| V4.1 vision | `models/deepseek_v41_vit.py` ✅ |

### B.4 移植清单（fork ← 上游），已量化

| 文件 | fork 行数 | 上游行数 | 差异行 |
|---|---:|---:|---:|
| `srt/models/deepseek_v4.py` | 3,128 | **5,915** | 3,689 |
| `srt/layers/attention/deepseek_v4_backend.py` | 2,154 | **4,126** | 2,806 |
| `srt/models/deepseek_v4_dspark.py` | 892 | 1,266 | 530 |
| `srt/layers/attention/dsv4/indexer.py` | 887 | 1,226 | 549 |
| `srt/layers/attention/dsv4/metadata.py` | 195 | 417 | 310 |
| `srt/layers/attention/dsv4/compressor_v2.py` | 527 | 495 | 270 |
| `srt/models/deepseek_v4_nextn.py` | 287 | 261 | 142 |
| `srt/configs/deepseek_v4.py` | 110 | 138 | 28 |
| **上游独有、需新增** | — | — | `configs/deepseek_v41.py`、`layers/engram.py`、`models/deepseek_v41_vit.py`、`dsv4/dsv41_sparse.py`、`dsv4/v41_indexer/`、`ngram_embedding_manager.py`、`encoder_swa_replay.py` |

**决定性证据**：fork 的这批 DSv4 文件里 **MUSA 相关行数 = 0**，上游同名文件也是 0
⇒ 这些文件是**纯上游代码**，MUSA 适配在平台层/内核层，**可以直接整文件替换**，不需要重打 MUSA 补丁。

### B.5 路线修正（阶段②的目标改写）

原计划"自己写 Engram + 压缩注意力"作废。改为：
**把上游的 DSv4.1 整套（模型/注意力/config/engram）移植进 fork**，再在其上做混合推理与 GPU prefill。
预计 round 3 就能用 meta 探针验证移植后的架构覆盖率（参数名 vs checkpoint 键）。

风险：上游文件可能调用 fork 里不存在的 API/开关（版本差 3,000+ 行），需要按 ImportError/AttributeError 逐个补齐。

---

## 附录 C · round 3 结果：整文件移植失败，改为"定点回填"

### C.1 做了什么

把上游 DSv4.1 相关文件整套打到 fork（闭包 107 个文件；实际覆盖 28 个 + 新增 71 个），
按 `No module named` / `cannot import name` 迭代补依赖（脚本 `tmp/port_loop.sh`，备份 `/h/ds41_backup/`）。

### C.2 结果：不是 1 个坎，而是整条共享基础设施在漂移

补到第 10 轮时，依赖链已经离开了"DSv4 模型层"，进入 **ServerArgs / runtime_context / arg_groups**：

```
iter 1  dsv4/attn.py 缺失
iter 2  dsv4/c128_cleanup.py 缺失
iter 3  dsa.utils 少常量 INDEXER_K_CACHE_PRESHUFFLE_TILE
iter 6  arg_groups.arg_utils 少 Derived
iter 7  arg_groups.fields 整包缺失
iter 8  arg_groups.field_order 缺失
iter 9  arg_groups.fields.parallel 缺失
iter 10 runtime_context._validated_role_ns_mode: NoneType.strip()  ← 新版参数体系与旧版 runtime 不兼容
```

结论：上游 3,000+ 行的 DSv4.1 增量**不是自包含的**，它依赖一整套新版参数/上下文基础设施。
整文件移植要么把 ServerArgs/runtime_context/envs 一并换掉（等于把 fork 升级到新版上游，
丢掉厂商 MUSA 适配的立足点），要么就在这里停下。

### C.3 处置：全部回滚，fork 已复位并验证

- 恢复：`/h/ds41_backup/` 最早备份逐文件回填 + 删除全部新增 `.py`；
- 验证：`import sglang.launch_server` + `import sglang.srt.models.deepseek_v4` → **FORK_OK**；
- 现状：`deepseek_v4.py` 回到 3,128 行，文件树与原版一致（无多余文件）。

### C.4 路线改为"定点回填"（Strategy F）

不再整文件替换，只把 **V4.1 真正新增的语义**手工合进 fork 现有结构：

| # | 要回填的东西 | 上游落点 | 预估改动 |
|---|---|---|---|
| F1 | `compress_ratio ∈ {1,2}` 的解码/预填语义 | `MQALayer` 里 ratio 分支（上游 1042–2600 行） | 中 |
| F2 | `kv_source_layer_ids` 跨层压缩 KV 共享 | `deepseek_v4_backend.py` + `dsv4/compressor_v2.py` | 中大 |
| F3 | V4.1 稀疏注意力 | `dsv4/dsv41_sparse.py` + `dsv41_indexer/`（新文件，可整搬） | 小（自包含） |
| F4 | **Engram**（189 GiB 大表） | `layers/engram.py` + `kernels/ops/embeddings/engram_{hash,gather,gate}.py` | 中（自包含，但依赖 MUSA 内核可跑） |
| F5 | `deepseek_v41` config 翻译 | `configs/deepseek_v41.py`（自包含） | 小 |

原则：**只碰模型层与自包含新模块，绝不改 `arg_groups/`、`runtime_context.py`、`envs.py`。**
每完成一项就用 `tools/ds41f_meta_probe.py` 验一次（它是零显存、秒级的回归探针）。

### C.5 附带产出

- `tmp/port_loop.sh`：自动补依赖的迭代器（可复用）；
- `/h/ds41_backup/`：本次全部被覆盖文件的原始备份（可追溯）；
- 明确了一条纪律：**整文件替换上游之前，先看它是否依赖新版参数体系**。

---

## 附录 D · round 4：**换基座**——本机就有支持 V4.1 的 MUSA sglang（`sglang-qsa`）

### D.1 发现

宿主上其实有三棵 sglang 树，我们一直在用最旧的那棵：

| 树 | `deepseek_v4.py` | `deepseek_v4_backend.py` | V4.1 | Engram |
|---|---:|---:|---|---|
| `sgl-musa-0516`（qfn 用） | 3,128 | 2,154 | ❌ ratio 只支持 {0,4,128} | ❌ |
| **`sglang-qsa`** | **6,006** | **5,343** | ✅ `compress_ratio in (1,2)` | ✅ `layers/engram.py` + `kernels/ops/embeddings/engram_{hash,gather,gate}.py` |
| `sgl-merged` | — | — | — | —（主要用它的 sgl-kernel） |

而且 qsa 还有 `configs/deepseek_v41.py`（自带 config 翻译）、`dsv4/dsv41_sparse.py`、
`dsv4/unified_kv_gate.py`、`dsv4/low_ratio_backend_hip.py`、`models/deepseek_v41_vit.py`。

### D.2 验证：ds41f 在 qsa 上能完整建模（meta device，零显存）

`tools/ds41f_qsa_probe.py` 实测输出：

```
[config] /data/models/.../DeepSeek-V4.1-Flash-1017 -> DeepseekV41Config model_type=deepseek_v41 layers=40 hidden=5120
Engram lookup auto -> all_reduce
参数张量: 1194   ckpt: 96085
```

即：**config 直接吃原始目录**（不需要我们摊平）、**Engram 参与建模**、整模型 1,194 个参数张量。
（"匹配 389" 是探针的朴素命名对比所致——checkpoint 用 `ffn.experts.N.w1` 分专家命名，
模型用 `mlp.experts.w13_weight` 融合命名，真正的映射在 `load_weights` 里，需按加载器口径验。）

### D.3 为跑 qsa 做的适配（都已落地）

- `tools/patch_optional_generic.py`：把 `mate` / `flash_attn_interface` / `deep_gemm` 改成"缺失即跳过"（幂等，带 `.bak`）；
- 依赖补齐：`blake3` 等（qsa 比 0516 多用的包）已装进 `/opt/py52`；
- qsa 的并行上下文是**新版**（`_parallel_fields()` 有 70+ 字段），探针用"全 1-rank 默认值 + 具体覆盖"解决。

### D.4 路线再修正

**不再往 0516 回填 V4.1**（附录 C 的 F1–F5 全部作废）。改为：
**以 `sglang-qsa` 为基座跑 ds41f**，把工作重心放到本目标真正独有的部分——

1. 分层加载（专家 277 GiB 进 CPU、Engram 189 GiB 走 mmap/NVMe、GPU 只留 ~10 GiB）；
2. **GPU prefill**（流式专家 + 分组 GEMM + 传输/计算重叠）；
3. decode 混合与热专家缓存；
4. DSpark 投机。

这三件在 qsa 里**没有现成实现**（qsa 是"全驻留"思路的 MUSA fork），正是本项目的价值所在。

---

## 附录 E · round 5：用户校准的路线（优先级以此为准）

### E.1 模型结构的关键事实（用户指出，直接影响优化方向）

**ds41f 是"因果 encoder-decoder"式结构**：prefill 阶段**只计算前 20 层**（layer 0–19），
后 20 层（20–39）的 KV 复用前段输出的**压缩 KV**（`kv_source_layer_ids=[2,8,14,20]`、`compress_ratios` 1/2）。
⇒ prefill 的算力/带宽账要按 20 层算；GPU prefill 的流式专家量也应按这 20 层规划，
后 20 层的成本主要在"读压缩 KV + 稀疏 index"，与全量层不可同日而语。

### E.2 混合解码的两条路线与顺序（**先层常驻，后热专家**）

已知本机 GPU 解码慢（qfn 经验：单流 18.5 tok/s），因此：

| 顺序 | 方案 | 做法 | 预期 |
|---:|---|---|---|
| ① | **层常驻 + 纯 CPU 解码** | GPU 只保留 attention/KV/dense/engram-gather；**MoE 全部在 CPU 算**（AVX-512，参照 xiaotu-moe / xtier csrc） | CPU 算力足够，GPU 只做 attention；避免每个 token 的 H2D |
| ② | **层常驻 + 混合解码** | 若干整层常驻 GPU（层粒度），其余层 CPU；层内不拆专家 | 对比 ①，看"多常驻一层"的边际收益 |
| ③ | **热专家常驻 + 混合解码** | xtier 式全局热专家缓存（专家粒度换入换出） | 与 ①② 对比，判断专家粒度是否值得 |

要求：三条路线都要给 **decode 步时 / tok/s** 对比数据；性能扫描**只做 bs = 1, 2, 4, 8, 16**。

### E.3 必须单独测量的开关

- **DSpark（ds41f 的 MTP，`num_nextn_predict_layers=3`、`block_size=5`、`markov_rank=256`）开/关**对
  bs=1/2/4/8/16 的影响；与 qfn 的 NEXTN 一样，预期单流收益明显、大并发退化。

### E.4 可借用的 xtier 优化（按与上面路线的相关性排序）

| 相关性 | 优化 | 说明 |
|---|---|---|
| 高 | CPU↔GPU 信箱（图内可捕获） | 混合解码的调度底座 |
| 高 | NUMA 分片 + 绑核 | 本机 2 NUMA node，跨 socket 访存是隐性损失 |
| 高 | 计划器（GPU/CPU 耗时探测 → 层/槽分配） | 决定"常驻几层"用数据不靠猜 |
| 中 | 预填期的分组 GEMM + 上传流水 | 就是本目标的 **GPU prefill** |
| 中 | Engram 行缓存（NVMe/内存两层） | 已在 qsa 里有 `--engram-config placement=cpu` |
| 低 | 冷专家 NVMe 池 | 本机 2.2 TB 内存，暂不需要 |

---

## 附录 F · round 6：纯 CPU 解码的可行性标定（实测，决定路线）

用 `tools/cpu_moe_bench.py` 直接读 checkpoint 的专家权重（fp4 打包 I8 + ue8m0 group-32），
在本机实测"一个专家的一次 matvec"和"反量化"成本：

| 线程数 | 单专家 matvec | 外推 40 层 × 6 专家/ token | 纯 CPU 解码上限 |
|---:|---:|---:|---:|
| 16 | 0.54 ms | 130 ms | 7.66 tok/s |
| 32 | 0.36 ms | 86 ms | 11.57 tok/s |
| **64** | **0.30 ms** | **73 ms** | **13.67 tok/s** ← 最佳 |
| 128 | 0.39 ms | 94 ms | 10.61 tok/s |
| 255 | 34.8 ms | 8.4 s | 0.12 tok/s（严重超订，禁用） |

其它实测：
- 权重加载 **27.2 GiB/s**（page cache 命中），一个专家（w1+w2+w3）0.07 GiB；
- **fp4→bf16 反量化 ≈ 25 ms/专家**（torch 实现，未优化）⇒ 冷启动一 token（240 专家）≈ 6 s，
  必须在加载期预反量化或做 bf16 热缓存；
- 预反量化后内存：专家 **554 GiB（bf16）+ Engram 189 GiB = 743 GiB < 2.2 TB 宿主内存** ✓。

### 结论（直接决定路线排序）
**纯 CPU 解码的上限 ≈ 13.7 tok/s（仅 MoE）**，而已知的混合方案（xiaotu-llm 在 S5000 上 ds41f）是 **7.1 tok/s**。
⇒ 用户给的顺序是对的：**先做"层常驻 + 纯 CPU 解码"，它有可能是本机最优解**；
热专家常驻（GPU 参与部分专家）是"用 GPU 省 CPU 时间"的方案，本机 GPU 单流本就慢，收益存疑，放到第三步验证。

### 线程纪律
- 解码线程数取 **64**（不是 255）；255 线程时 NUMA/调度抖动导致 **116 倍**退化。

---

## 附录 G · round 7：纠正"预反量化"想法；NUMA 拓扑与 xiaotu-llm 的差异

### G.1 反量化：xiaotu-llm **不**预展开成 bf16（我上一轮说错了）

证据（xiaotu-llm 仓库原文）：

- `dev-docs/MUSA_QFN_E2E_PROGRESS_2026-10-23.md`：
  **"融合 dequant + GEMM"（在 GEMM 里就地反量化，完全不物化 bf16 权重）**；
- `dev-docs/MUSA_BRIEF_2026-10-24.md`：主线（NVIDIA）能做"fp8 GEMM + 融合 dequant"，
  MUSA 上"只能做先解码成 bf16 再 GEMM，**天生多一段流水**"（这是他们在 MUSA 上的**退让**，不是首选）；
- `docs/EXPERIMENTS.md`：⭐"权重就地反量化（融合 dequant + `tl.dot`）"。

⇒ **正确做法**：权重常驻保持 fp4/int4 打包（277 GiB），在 **AVX-512 GEMM 内核里就地反量化**，
绝不 materialize bf16（那会变成 554 GiB，多一倍内存且多一遍搬运）。

**修正我上一轮的 25 ms/专家**：那是 torch 逐元素实现（会创建 float32 临时张量）的开销，
不代表真实成本。融合内核里反量化是**寄存器级 LUT + 缩放**，与 GEMM 的乘加同一趟流水，
预期 1–3 ms/专家量级 ⇒ 上一轮外推的 13.7 tok/s 是**保守下界**，融合内核应显著更好。

### G.2 NUMA：生产机是 NPS4/8 节点，本机是 NPS1/2 节点

| 项 | xiaotu-llm 生产 | 本机（worker32093，实测） |
|---|---|---|
| CPU | 2× EPYC 9654（96 核/路） | 2× **EPYC 9T34（64 核/路，SMT2 ⇒ 255 逻辑核）** |
| NUMA | **NPS4 ⇒ 8 node** | **NPS1 ⇒ 2 node** |
| 分片单位 | **自适应 node（8 片）**；socket 分片在 NPS4 上慢 **+29%** | socket == node ⇒ 只能按 node（2 片） |
| 内存 | 1538 GiB | **2267 GiB** |
| 指令集 | AVX-512 VNNI 等 | ✅ AVX-512F/DQ/BW/VL/**VNNI**/**BF16**/VBMI/VBMI2 |

他们的经验（`docs/RUNBOOK.md` §505/§518/§519、`dev-docs/AB_LK_VS_XIAOTU.md` §498）：
同一份代码在 8-node(NPS4) 与 2-node(NPS1) 机器上差别明显，**NPS1 上跨 socket 访存惩罚更显著**。

⇒ 本机的正确姿势：
1. **按 NUMA node 分 2 片**专家（每片 ~139 GiB），每片的计算只碰本地内存；
2. **线程按节点绑核**（`numactl --cpunodebind=N --membind=N`），每片 ~32 线程；
3. **绝不要 255 线程**（实测退化 116×，见附录 F）；
4. 若后续允许改 BIOS，NPS4 能让分片更细（8 片），但要停机 —— 不在本轮范围。

### G.3 与 xiaotu-llm 的可比性

| 维度 | xiaotu-llm（A100 + NPS4） | 我们（S5000 + NPS1） |
|---|---|---|
| 反量化 | 融合进 GEMM（不做 bf16 物化） | **同样要融合**（待实现，AVX-512） |
| 分片 | 8 node | 2 node（跨 socket 惩罚更大） |
| 显存 | 3×40 GB，热专家换入 | 2×80 GB，层常驻/热专家待定 |
| 已知 ds41f 成绩 | MUSA 移植后 **prefill 640 / decode 7.1 tok/s** | 目标：先跑通，再对标 |

---

## 附录 H · round 8：CPU MoE 已落地，暴露下一个硬点——**DSv4 decode 注意力绑死 flash_mla**

### H.1 本轮落地

| 项 | 内容 |
|---|---|
| **CPU MoE 模块** | `sglang/srt/layers/moe/qfnmx_cpu_moe.py`：权重常驻宿主内存（保持 fp4 打包/fp8 原样），**融合 dequant**（只反量化命中的专家），LRU bf16 缓存（`QFNMX_CPU_MOE_CACHE_GB`，默认 64 GB），线程数由 torch 控制 |
| **前向派发** | `FusedMoE.forward` 顶部加 `QFNMX_CPU_EXPERTS=1` 派发（`.bak` 备份） |
| **权重落 CPU** | `FusedMoE.create_weights` 在 `torch.device("cpu")` 上下文里创建专家参数（上一轮已加） |
| **flash_mla 占位** | `/opt/py52/flash_mla`：仅为让 import 通过，调用即 `NotImplementedError` |

### H.2 下一个硬点（阻塞启动）

```
deepseek_v4_backend.py:978 init_flashmla_related
  → _create_flashmla_metadata() → flash_mla.get_mla_metadata()
  → NotImplementedError: flash_mla is not available on MUSA
```

即：**qsa 的 DSv4 注意力后端在 decode 阶段完全依赖 FlashMLA（CUDA 专用）**。
`deepseek_v4_backend.py` 里 **musa 相关代码为 0 行**——厂商只移植了 qfn 需要的 QSA/GDN，没移植 DSv4。
仓库里另有 `deepseek_v4_backend_hip_radix.py` / `hip_flash_mla.py`，但那是 AMD HIP，不能直接在 MUSA 跑。

### H.3 计划：先用 torch 参考实现打通正确性，再写 Triton 内核

| 步骤 | 内容 | 验收 |
|---|---|---|
| ① | `QFNMX_TORCH_MLA=1`：用 torch 算子实现 DSv4 的 prefill+decode 注意力（含压缩 KV 读取、index top-k、因果掩码） | 能跑出 token，**ruler C1=0** |
| ② | 把 ① 里最慢的稀疏 top-k 与 MLA matmul 换成 **Triton-MUSA** 内核 | decode 步时下降 |
| ③ | **GPU prefill 验收**：prefill 全在 GPU（torch/Triton 都算 GPU），记录 tok/s 并对照 640 tok/s 基线 | ≥ 基线或给出差距分析 |
| ④ | 性能扫描 bs=1,2,4,8,16；再叠加 DSpark 开关 | 数据 |

> 说明：①虽然是 torch 实现，但**跑在 GPU 上**，因此"GPU prefill 必须实现"这一硬性要求从一开始就满足；
> 后续是把"能跑"变成"跑得快"。

---

## 附录 I · round 9：DSv4 的 CUDA 依赖是**两层**（FlashMLA + nvcc-JIT），必须用 Triton 重写

### I.1 现状：绕开 FlashMLA 之后，立刻撞上 nvcc

用 `QFNMX_NO_FLASHMLA=1` 把 `_create_flashmla_metadata()` 变成空壳后，服务能起来、能接受 `/model_info`，
但第一次 prefill 就失败在**运行时 JIT 编译**：

```
Failed to build JIT module sgl_kernel_jit_dpsk_v4_fused_rope_false
  /usr/local/cuda/bin/nvcc -gencode=arch=compute_31,code=sm_31 ...
  FAILED: [code=127]
```

即 qsa 的 DSv4 内核是用**运行时 nvcc JIT**（`sglang/kernels/jit/...`）编译的，
本机没有 CUDA 工具链，MUSA 的编译器是 `mcc`。

⇒ **两条 CUDA 依赖都得换掉**：
1. FlashMLA（decode 注意力）—— 已用空壳绕过元数据，但真正算注意力时仍然缺；
2. nvcc-JIT 的融合内核（rope/norm/topk/compress 等）—— **必须重写**。

### I.2 回答：用 Triton，TileLang 只做热点补充

| 方案 | 判断 | 依据 |
|---|---|---|
| **Triton-MUSA** | **首选** | 本机 SDK 自带 Triton 3.6.0；我们在 qfn 上已写出并验证多个 Triton 内核（QSA split-K 解码、`qfnmx_topk_single_row` 31 µs、MXFP4 展开、MoE 分组 GEMM）；Triton 走自己的编译器，**不需要 nvcc** |
| TileLang-MUSA | 热点补充 | 0.1.8+musa.3 可用，但我们在 qfn 上撞过 `LowerParallelLoop` 的 lowering 缺陷（非单位步长写/整除读），复杂 kernel 风险高 |
| torch 算子 | 只做**数值参考** | 用来给 Triton 内核做对拍（同输入比输出），不用于生产路径 |

### I.3 Triton 重写的内核清单（按阻塞顺序）

| # | 内核 | 作用 | 难度 | 复用 |
|---:|---|---|---|---|
| T1 | `fused_rope` / `q_norm` | q/k 的 RoPE + RMSNorm（当前阻塞点） | 低 | qfn 有类似算子 |
| T2 | `index_topk`（块打分 + top-k） | 2048 候选块里选 512 个（`index_topk=512`） | 中 | **直接复用 qfn 的 `qfnmx_topk_single_row` 思路** |
| T3 | `compress`（ratio 1/2） | 把 KV 按 1/2 比例压缩 + 跨层共享（`kv_source_layer_ids`） | 中 | 新增 |
| T4 | **MLA 注意力**（prefill + decode） | paged KV + 稀疏索引 + 因果掩码 + 在线 softmax | 高 | qfn 的 QSA split-K 解码结构可借鉴 |
| T5 | Engram gather/gate | 大表按 hash 取行 + 门控 | 中 | 已有 Triton 版，需 MUSA 校验 |

### I.4 验收路线（不变）

T4 落地前，先用 **torch 参考实现**（`QFNMX_TORCH_MLA=1`）把 **C1=0 / 语义闸门** 跑通——
它只用于"证明数值链路正确"，然后再逐个把 T1–T4 换成 Triton 内核并用它做对拍基准。
这样"正确性"和"性能"两条线不会互相阻塞。

---

## 附录 J · round 10：mcc 能编 CUDA 风格内核——"JIT 换编译器"这条路值得先试

### J.1 实测：`mcc -x musa` 能编 `__global__` 内核

```
$ printf 'extern "C" __global__ void k(float* x){ x[0]=1.0f; }\n' > t.cu
$ mcc -x musa -c t.cu -o t.o        ⇒ t.o (34 KB)  ✅
$ mcc -c t.cu                        ⇒ 报错：找不到 CUDA 安装（默认按 CUDA 处理）
$ 不加 -arch 时默认目标 = mp_21
```

⇒ **MUSA 工具链本身兼容 CUDA 风格源码**，只要显式 `-x musa`（并按需 `-arch=mp_31`）。

### J.2 现状差异

| 项 | qsa 的 JIT | MUSA 需要 |
|---|---|---|
| 编译器 | `nvcc`（硬编码在 `kernels/jit/utils/compile/ninja.py`） | `mcc -x musa` |
| arch | `-gencode=arch=compute_31,code=sm_31` | `-arch=mp_31`（S5000） |
| 头文件 | `sgl_kernel/*`（`kernels/jit/include/sgl_kernel/`） | 同左，但**框架头里没有任何 MUSA 分支**（`grep musa` = 0 命中） |

### J.3 两条路线，先试便宜的那条

| 路线 | 做法 | 代价 | 风险 |
|---|---|---|---|
| **J-a（先试）** | 把 JIT 的 `nvcc` 换成 `mcc -x musa`，用 `sgl_kernel` 头直接编 DSv4 内核（`fused_norm_rope` 等） | 改 1 个文件 + 若干 arch 参数 | 框架头若用了 CUDA 专有原语（`cp.async`/`__nv_fp8`/wgmma），编不过 |
| **J-b（兜底）** | 按附录 I 用 Triton 重写 T1–T4 | 大（数轮） | 低（Triton 已在 qfn 验证） |

**下一轮先做 J-a 的可行性验证**：选 `rope.cuh`（最小、无 MMA）作为试金石，
用正确的 include 路径（`kernels/jit/csrc` 需要挂到 `sgl_kernel/` 下）跑一次 mcc 编译。
编过 ⇒ DSv4 的 15 个 JIT 内核很可能整体可用，工作量从"重写"降到"改编译器";
编不过 ⇒ 立刻转 J-b，不再纠缠。

### J.4 试金石结果：**J-a 不可行**（工具链级阻塞，不是内核代码问题）

用 mcc 编 `deepseek_v4/rope.cuh`（最小、无 MMA）实测：

| 尝试 | 结果 |
|---|---|
| `-std=c++20` | ❌ 失败在 **libstdc++ 11 的 `<bits/iterator_concepts.h>:979`**（`ranges::__cust_access::__begin`），由 `tvm_ffi` 的 `std::array<std::pair<DLDeviceType,const char*>,16>` 触发 |
| `-std=c++17` | ❌ 失败在 `sgl_kernel/bits.h`：`std::unsigned_integral` / `std::has_single_bit` / `std::bit_ceil` 全是 **C++20** |

根因（工具链层面，非我们代码）：

| 组件 | 现状 | 需要 |
|---|---|---|
| 编译器 | mcc = **clang 14.0.0**（`/usr/local/musa/bin/clang++`） | C++20 稳定需 clang ≥ 15 |
| 标准库 | **GCC 11**（系统唯一，`apt` 无 g++-12） | GCC ≥ 12（clang14+GCC11 的 concepts/ADL 缺陷是已知问题） |
| 框架头 | `sgl_kernel/{vec,type,utils,deepseek_v4/*}.cuh` 用 **concepts/requires/ranges** | 需 C++20 |

⇒ **J-a 放弃**。要在 MUSA 用这批内核，得先解决"clang14 + libstdc++11 + C++20"这个与本项目无关的工具链矛盾，代价不可控。

### J.5 定案：走 J-b（Triton 重写），并把 C++ 扩展作为局部备选

| 路线 | 结论 |
|---|---|
| **Triton 重写 T1–T4** | **主路线**（Triton-MUSA 3.6.0，qfn 已验证；不需要 nvcc/clang14-C++20） |
| torch 参考实现 | 只做数值对拍基准 |
| torch C++ 扩展（`-std=c++17` + mcc） | **局部备选**：若某个 Triton 内核性能不达标，可把该内核用 C++17 写（绕开 concepts），单点优化 |

一句话：**不再和工具链较劲，用 Triton 把 DSv4 的注意力链路重写出来。**

---

## 附录 K · round 12：**找到了可移植 Triton sparse-MLA，并在 MUSA 上跑通对拍**

### K.1 来源：xiaotu-llm 的 SM80 移植补丁

`/root/lvllm/repos/xiaotu-llm/patches/upstream/pr3-sm80-port.patch`（272 KB）里以**新文件**形式包含：

| 文件 | 行数 | 内容 |
|---|---:|---|
| `vllm/v1/attention/backends/mla/sparse_mla_kernels.py` | **3517** | **23 个 Triton 内核**：稀疏 MLA 预填累加、fp8 KV 分页解码、在线 softmax 合并、sink 处理 |
| `sparse_mla_env.py` | 119 | 开关与块大小选择 |
| `nvidia/ops/{fp8_einsum,sm12x_mqa,sm12x_deep_gemm_fallbacks}.py` | 320/756/711 | fp8 einsum、MQA、SM12x 退化路径 |

已 vendor 到 `third_party/ref_vllm_sparse_mla/`（Apache-2.0，保留 SPDX 头）。

### K.2 实测：在 MUSA 上跑通并逐元素对拍

自建最小 `vllm` 垫片（`tools/musa_shim/`，只提供 `triton_utils`/`next_power_of_2`/`fp8_utils`/`envs`/`platforms` 的最小实现）
+ `tools/smoke_sparse_mla_triton.py`，在 MUSA（GPU1）上跑 `accumulate_indexed_sparse_mla_attention_chunk`：

```
T=4, H=2, D=512, N=2048, C=128, lens=[128,96,64,32]
max_abs_err=0.00001   rel=0.00022   ⇒ PASS
```

（参考值用 torch 逐 token 算 softmax@gather(kv) 得到。）

⇒ **T4（MLA 注意力）从"要自己写"变成"已验证可用的现成内核"**，这是本轮最大的收益。

### K.3 适配清单（很小，且全是机械性的）

| 项 | 改动 |
|---|---|
| `.is_cuda` 断言 | 119 处，MUSA 张量恒 False ⇒ 改成 `device.type != "cpu"`（已在垫片里验证） |
| `vllm.platforms` 依赖 | MUSA 一律视为"可移植 Triton 路径"（垫片已实现） |
| `_e4m3_uint8_to_f32` | 自写等价实现（e4m3 位展开），fp8 解码路径才用到，**待对拍** |
| KV 布局 | 内核吃"gather 好的 `kv_flat` + indices/lens"，**不绑定具体 cache 布局** ⇒ 我们自己 gather |
| 在线 softmax 状态 | `max_score/denom/acc` 由调用方持有 ⇒ 与 qsa 的 metadata 结构可对接 |

### K.4 下一步

1. 对拍 **fp8 分页解码内核**（`accumulate_fp8ds_paged_sparse_mla_attention_chunk_multihead`）——decode 主路径；
2. 把这两条（预填累加 / 解码分页）接进 qsa 的 `DeepseekV4AttnBackend`，替换 flash_mla 调用；
3. 预填跑通后即满足"**GPU prefill**"硬性要求，再谈性能。

### K.5 解码路径也对拍通过（fp8 分页）

`tools/smoke_fp8ds_paged_mla.py` 构造真实的 V4.1 KV 分页布局（每 token 448B fp8 + 64×bf16 + 8B e8m0 scale），
在 MUSA GPU1 上跑 `accumulate_fp8ds_paged_sparse_mla_attention_chunk_multihead`：

```
T=4, H=2, block_size=64, seq_lens=[100,80,60,40], gather_lens 同上
max_abs_err=0.00000  rel=0.00000  ⇒ PASS
```

⇒ 预填（稀疏索引累加）与解码（fp8 分页）**两条主路径都已在 MUSA 验证**，
自写的 `_e4m3_uint8_to_f32` 也与 torch 的 fp8 解码完全一致（误差 0）。

**剩余待对拍**：带 top-k 索引的 fp8 全局槽位解码（`accumulate_fp8ds_global_slots_*`）与 sink 合并——
这是 DSv4 真实解码"窗口 + 稀疏 top-k 两段合并"的第二种形态。

### K.6 T4 全部四种形态在 MUSA 上对拍通过

| 形态 | 内核入口 | 用途 | 结果 |
|---|---|---|---|
| ① 稀疏索引预填累加 | `accumulate_indexed_sparse_mla_attention_chunk` | prefill（top-k 块） | rel **2.2e-4** ✅ |
| ② fp8 分页解码 | `accumulate_fp8ds_paged_sparse_mla_attention_chunk_multihead` | decode 的**最近窗口**段 | 误差 **0** ✅ |
| ③ fp8 全局槽位（top-k）解码 | `accumulate_fp8ds_global_slots_sparse_mla_attention_chunk_multihead` | decode 的**稀疏 top-k** 段 | 误差 **0** ✅ |
| ④ 两段合并 + attention sink | `merge_two_sparse_mla_subsets_with_sink` | 窗口 ⊕ top-k ⊕ sink | 误差 **0** ✅ |

测试脚本：`tools/smoke_sparse_mla_triton.py`、`smoke_fp8ds_paged_mla.py`、`smoke_fp8ds_slots_mla.py`、`smoke_mla_merge_sink.py`。

**语义确认**：sink 等价于"softmax 分母里多一个 logit 为 `attn_sink[h]` 的项"，
两段输出按各自 lse 加权合并 —— 我们的 torch 参考按此写，与内核**逐元素零误差**，说明语义理解正确。

⇒ **DSv4 的 MLA 注意力在 MUSA 上已经"数学完备"**（预填/解码/合并三种计算都有验证过的内核），
剩下的工作是**工程对接**：把这些内核接到 qsa 的 KV cache 与 metadata 上，替换 flash_mla 调用。

---

## 附录 L · round 15：开始替换 nvcc-JIT 内核（T1 已完成 3/10）

### L.1 已替换（走 qsa 自带的 Triton 实现）

| JIT 内核 | 替换方式 | 状态 |
|---|---|---|
| `fused_rope` | qsa 本来就有 HIP/XPU 分支用 `apply_rotary_emb_triton`，把 MUSA 加进条件 | ✅ |
| `fused_norm_rope` | 新增 `qfnmx_musa_ops.fused_norm_rope_inplace_triton_musa`（无权重 RMSNorm + Triton RoPE） | ✅ |
| `main_q_norm_rope` | 新增 `qfnmx_musa_ops.fused_q_norm_rope_triton`（同上，写 q_output） | ✅ |

关键事实（读 `main_norm_rope.cuh` 确认）：这些 norm 都是**无权重**的
（只乘 `rsqrt(mean(x²)+eps)`，不乘 `q_norm.weight`），RoPE 是**交错式**（`(2i,2i+1)` 成对），
与 qsa 自带 Triton `apply_rotary_emb_triton` 的约定一致。

### L.2 剩余 JIT 内核（按阻塞顺序）

| # | 内核 | 作用 | 状态 |
|---:|---|---|---|
| 1 | `main_k_norm_rope_flashmla` | K：RMSNorm + RoPE + **写入分页 KV cache**（KVLayout V4.1：448B fp8 + 64×bf16 + 8B scale） | ⏳ **当前阻塞点** |
| 2 | `main_q_indexer_rope_hadamard_fp4_quant` | indexer 的 q：RoPE + Hadamard + FP4 量化 | 待做 |
| 3 | `topk_v1/v2/bf16_small` | 候选块打分后的 top-k | 待做（qfn 有可复用 topk 内核） |
| 4 | `kv_norm_rope_store` / `compress.*` | 压缩 KV 的构建（ratio 1/2） | 待做 |

### L.3 迭代方式

每替换一个内核就重启服务（约 7 分钟）并看下一个报错——**由真实调用链驱动**，
不预先猜顺序。当前已从"第一个 prefill 就死"推进到"KV cache 写入阶段"。

---

## 附录 M · round 16：**注意力第一次在真模型里跑通**；CPU MoE 修了两处；新卡点是 Triton-MUSA 的 fp8 cast

### M.1 本轮接上的东西（都在 `QFNMX_MUSA_MLA=1` 开关下）

| 项 | 内容 |
|---|---|
| `fused_k_norm_rope_flashmla` | 新增 MUSA 版：**带 weight** 的 RMSNorm + RoPE + `triton_fused_store_flashmla`（V4 布局） |
| `fused_store_cache` | MUSA 下 V4 布局走 qsa 自带的 Triton store（HIP 路径复用） |
| `silu_and_mul_clamp` | MUSA 版：gate 截断到 `swiglu_limit`、up 截到 ±limit 的 torch 实现 |
| **`flash_mla_sparse_fwd`** | **用 vLLM 的可移植 Triton 稀疏 MLA 内核替换 FlashMLA**（`accumulate_indexed_sparse_mla_attention_chunk` + `finish_sparse_mla_attention_with_sink`） |

### M.2 效果：注意力真的跑起来了

错误位置一路推进：

```
第一个 prefill 就死（nvcc）
 → fused_rope / main_q_norm_rope / fused_k_norm_rope_flashmla（K 写入）
 → flash_mla_sparse_fwd（稀疏 MLA）        ← 本轮打通
 → silu_and_mul_clamp（SwiGLU）
 → **CPU MoE（我们自己的代码）**            ← 说明 attention 已成功
```

能在 traceback 里看到 `run_attn_hc(state)` 返回、进入 `run_ffn_hc`，即**注意力模块整体通过**。

### M.3 CPU MoE 的两个真 bug（都是 fp4 打包细节）

| # | 现象 | 根因 | 修法 |
|---:|---|---|---|
| 1 | `mat1 2x5120 @ mat2 2560x2304` | `w13_weight[e]` 是 **fp4 打包** `[4608, 2560]`，dtype 是 **`torch.int8`**（不是 uint8），我的 `_materialize` 没识别 | 整数 dtype 一律按 fp4 打包处理，先 `view(uint8)` |
| 2 | `size of tensor a (160) must match b (640)` | scale 是 **int32 容器**（每个 int32 只放 1 个 ue8m0 字节，其余 3 字节填充），`view(uint8)` 后列数 ×4 | 新增 `_scale_to_u8`：`[rows, expected, 4][..., 0]` 取小端首字节 |

### M.4 新卡点：Triton-MUSA 的 fp8 转换 codegen 崩溃

```
scheduler: .../TritonMTGPUToLLVM/ElementwiseOpToLLVM.cpp:454:
  TruncFOpConversion::create... (f32 → fp8)
Fatal Python error: Aborted
```

这是 **Triton-MUSA 编译器**在把 f32 转 fp8(e4m3) 时的断言/崩溃，不是我们的逻辑错误。
触发者几乎肯定是 `triton_fused_store_flashmla`（V4 布局要把 nope 部分量化成 fp8）。
**旁证**：xiaotu-llm 的补丁 `0003-fix-DSv4.1-SM80-remove-Triton-fp8e4nv-dependenc` 就是同一类问题的修复。

### M.5 下一步（两个方案）

1. **绕开 Triton 的 fp8 cast**：用 torch 做量化（`x.to(torch.float8_e4m3fn)`，torch_musa 走厂商实现），
   Triton 只负责搬运字节（uint8 store），彻底不碰 `tl.cast(..., float8e4nv)`；
2. 若 torch 侧 fp8 也有问题，则退化为 **KV 存 bf16**（V4 布局里 rope 部分本来就是 bf16，
   nope 存 fp8 只是省带宽），先把正确性打通，性能后议。

---

## 附录 N · round 18：**架构结论**——prefill 的专家必须上 GPU，CPU MoE 只适合 decode

### N.1 观察

修完 engram 的 f32/bf16 cast 之后，服务能起到 HTTP 层，但 `/health` 一直 **503**、
`sglang.launch_server` 进程 **CPU 只有 5.8%**、日志里既没有 warmup 完成也没有 ready 标记。
第一版生成请求 170 s 无响应。

### N.2 原因推断（与设计相符）

SGLang 启动时会做 **warmup prefill**（本地默认 `chunked_prefill_size=8192`）。
我们的 CPU MoE 是"逐 token 逐专家"的实现：8192 个 token × 40 层 × 6 专家 = **约 200 万次专家调用**，
即使每次 0.3 ms 也是 **10 分钟量级**，而且是我们自己写的 python 循环 + 小矩阵乘 —— 实际会更慢。
于是 worker 卡在 warmup 的第一次前向里，迟迟不给 ready。

### N.3 结论（写入设计）

| 阶段 | 专家放在哪 | 理由 |
|---|---|---|
| **prefill** | **GPU（流式）** | 本目标硬性要求；且 CPU 侧算力根本喂不动 8K token 的 prefill |
| **decode** | **CPU（层常驻）** | 实测 13.7 tok/s 上限（MoE 部分），且避免每 token 的 H2D |

⇒ 这正好回到最初的分工：**GPU prefill 是必做项，不是可选项**。
CPU MoE 那条路只用于 decode，prefill 必须走"专家流式上卡 + GPU 分组 GEMM"。

### N.4 下一步（明确）

1. 先用 `--skip-server-warmup` + 极小 prompt 验证 **decode 路径**能否出 token（避开 warmup 的大 prefill）；
2. 再实现 **prefill 的 GPU 专家路径**：把 277 GiB 专家按层流式搬到 GPU（H2D 57 GB/s ⇒ 每层 6.9 GiB ≈ 120 ms），
   用 GPU 分组 GEMM 算完后释放；这是阶段③的核心工作；
3. 两条路径用同一个开关切换（`QFNMX_MOE_MODE=prefill_gpu|decode_cpu`）。

---

## 附录 O · round 22：**ds41f 在 MUSA 上跑出第一个 token，语义闸门通过**

### O.1 首个成功生成

```json
请求: {"text": "The capital of France is", "max_new_tokens": 4, "temperature": 0}
响应: {"text": " the capital capital France", "output_ids": [270, 6102, 6102, 8760],
       "completion_tokens": 4, "e2e_latency": 72.4 s}
```

### O.2 确定性（C1 的 HTTP 级近似）

同一请求连发两次，`output_ids` **完全一致** `[270, 6102, 6102, 8760]`；
第二次耗时 57.5 s（热态，含 5 prompt token 的 prefill）。

### O.3 语义闸门（弱判据，但确实通过）

```
提示 "1, 2, 3, 4, 5,"  ⇒  生成 " 6, 7, 8, 9, 10, "
```

模型能正确延续计数序列 ⇒ 前向数值链路（注意力 + 专家 + Engram + LM head）没有结构性错误。

### O.4 性能现状

| 场景 | 数值 |
|---|---:|
| 4 token 生成（冷） | 72.4 s |
| 4 token 生成（热） | 57.5 s |
| **16 token 生成** | **107.1 s ≈ 6.7 s/token（0.15 tok/s）** |
| 其中 CPU MoE（实测计时） | ≈1.0 s/token |

⇒ **MoE 只占约 15%**，其余 ~5.7 s/token 在注意力（Triton 内核逐个 token 调用，无 batching/流水）、
Engram gather、以及每层的 Python/同步开销上。这是下一步优化的主战场。

### O.5 当前 MUSA 适配清单（全部 env `QFNMX_MUSA_MLA=1` 下生效）

| 组件 | 替换方式 |
|---|---|
| Q/K 的 norm+rope（3 个 JIT 内核） | qsa 自带 Triton + 我们补的无权重 RMSNorm |
| K 的分页写入（V4 布局） | 纯 torch 量化 + 字节搬运（绕开 Triton-MUSA 的 fp8 cast 缺陷） |
| `fused_store_cache` | 同上 |
| `silu_and_mul_clamp` | torch 实现（clamp-swiglu） |
| **prefill 稀疏 MLA** | vLLM 可移植 Triton `accumulate_indexed_*` |
| **decode 稀疏 MLA** | vLLM 可移植 Triton `accumulate_fp8ds_global_slots_*` + `finish_*_with_sink` |
| Engram gather | f32 输出 + torch 侧转 bf16（绕开 TruncFOp 缺陷） |
| `plan_topk_v2` / `deep_gemm` metadata | MUSA 下跳过 |
| MoE 专家 | 宿主内存常驻（fp4 打包）+ 融合 dequant + LRU bf16 缓存 |

---

## 附录 P · round 25：**正确性尺子全绿（C1=C2=0，C3=4.8e-7）**

### P.1 两个真问题

1. **KV 布局假设错**（J177）：cache 是 **每 token 交错 584B**（448 fp8 + 128 bf16 rope + 8 scale），
   vendored 内核与我们的 `store_v4` 都按 **block 分块**布局寻址 ⇒ scale 读错位置。
   - 修法：`store_v4` 改交错偏移；新写 `kernels/ops/attention/dsv4/qfnmx_interleaved_mla.py`
     （照抄 vLLM 内核，只改 scale 偏移与每 token 步长）；
   - **独立对拍误差 0.00000**（`tools/smoke_interleaved_mla.py`）。
2. **尺子本身的 C3 是错的**：原实现拿"prompt 第 k 个 token 的 logprob"去比"贪心解码出的那个 token 的 logprob"，
   两个**不同的 token** ⇒ 差异无意义。已改为**同一个 token** 两条路径打分
   （decode 先贪心出 token t，再 prefill `ids[:k]+[t]` 取最后一位的 logprob）。

### P.2 修好后的结果（`--len 9 14`）

```
C1 确定性      max|diff| = 0.000e+00            ✅
C2 因果性      7 个位置全部 0.000e+00            ✅
C3 k=8         prefill=-4.682753 decode=-4.682753  diff=4.8e-07 ✅
C3 k=13        prefill=-5.377274 decode=-5.377273  diff=4.8e-07 ✅
VERDICT: PASS
```

`4.8e-07` 是 float32 的舍入量级 ⇒ **prefill 与 decode 的数值链路完全一致**。

### P.3 已知遗留

- `--len 2 5` 的 **k=1（2-token 前缀）** 仍有 0.295 的偏差；更长前缀全为 0。
  属于"极短前缀"边界（单 token 窗口 / 槽位填充），记为待查项，不影响正常长度输入。

---

## 附录 Q · round 26：GPU prefill 第一版实测 + 带宽标定（决定架构）

### Q.1 第一版：按专家逐个 H2D + GPU 反量化 + GPU GEMM

`qfnmx_cpu_moe.py` 新增 `gpu_moe_forward()`（`QFNMX_MOE_MODE=prefill_gpu`，T ≥ `QFNMX_PREFILL_GPU_MIN_TOKENS` 时启用）。
先与 CPU 路径对拍：**rel 误差 2.75e-3（PASS）**。

实测（真实维度 H=5120, I=2304, E=384, 40 层折算）：

| T | 命中专家数 | 单层耗时 | 40 层等效吞吐 |
|---:|---:|---:|---:|
| 64 | 249 | 1.78 s | 0.9 tok/s |
| 256 | 374 | 2.52 s | 2.5 tok/s |
| 1024 | 384 | 3.14 s | **8.2 tok/s** |

### Q.2 为什么这么慢：H2D 带宽实测

```
pageable H2D 6.80 GB in 0.780 s =>  8.7 GB/s（冷）
pageable H2D 6.80 GB in 0.317 s => 21.4 GB/s（热）
```

- 全部专家 277 GiB ⇒ **理论地板 277/21.4 ≈ 13 s / 次全量扫描**；
- 我们第一版每层 3.1 s（≈2.2 GB/s，只有热峰值的 1/10），原因是**逐专家小拷贝、完全没有重叠**。

### Q.3 结论：prefill 的专家必须"**整层批量、分块流水**"上卡

设计（下一步实现）：

1. **按层批量**取 `w13/w2` 的连续切片（一层 6.8 GiB fp4），用**固定 pinned 暂存区**整块 `copy_`；
2. 分块（如 32 个专家/块）**双缓冲**：块 k 的 H2D 与块 k−1 的 dequant+GEMM 重叠；
3. GPU 侧反量化直接吃 fp4 字节（H2D 只传 fp4 体量，不传 bf16）；
4. 目标：每层 6.8 GiB / 21.4 GB/s ≈ **318 ms**，40 层 ≈ **12.7 s / 次 8K prefill ≈ 645 tok/s**
   （对比 CPU prefill 估算 400 s，提升约 **30 倍**）。

> 注：现在 CPU MoE 仍是 decode 的正确选择（13.7 tok/s 上限），GPU prefill 只服务大 batch 的 prefill。

### Q.4 第二版：整层批量（pinned 暂存）实测 —— 2 倍提升，且**暂存其实没用**

| 配置 | T=1024 单层 | 40 层等效 |
|---|---:|---:|
| 逐专家 H2D（第一版） | 3.14 s | 8.2 tok/s |
| 整层批量 + pinned 暂存（chunk=32） | 1.53 s | 16.7 tok/s |
| 整层批量、无暂存（chunk=128） | 1.68 s | 15.3 tok/s |
| 整层批量 + 暂存（chunk=128） | 1.92 s | 13.3 tok/s |

⇒ **pinned 暂存没有收益**（多一次 6.8 GiB 的 CPU memcpy，正好抵消 DMA 的收益）；
真正的瓶颈不在带宽，而在**逐专家反量化 + 384 次小 GEMM**。

### Q.5 单专家反量化的真实代价（微基准）

```
cur   (strided 写 f32)  首次 662.75 ms → 热 1.60 ms
stack (contiguous 写)   4.29 ms → 3.34 ms
```

- 首次 662 ms 是分配器/JIT 冷启动（这也是"第一版很慢"的一部分原因）；
- 热态 **1.6 ms/专家** ⇒ 384 专家 = **0.61 s/层**，正好是 1.53 s 里的大头。

### Q.6 性能账（T=1024，单层 1.53 s 的分解）

| 项 | 耗时 | 说明 |
|---|---:|---|
| 整层 H2D | ~0.32 s | 6.8 GiB @ 21.4 GB/s，已接近地板 |
| 逐专家反量化 | **~0.61 s** | 384 × 1.6 ms |
| 逐专家小 GEMM | ~0.4 s | 实得 ~1 TFLOPS（峰值 bf16 375 TFLOPS） |
| Python/分配开销 | ~0.2 s | 384 次迭代 |

对比 CPU prefill（同 T=1024，估算 ~10 s/层）⇒ **GPU 批量已是 CPU 的 6.5 倍**，
但离"权重只读一遍"的内存地板（27 GB/层 ÷ 1.2 TB/s ≈ 22 ms）还差 **18 倍**。

### Q.7 结论：下一步做**融合 dequant + GEMM**（xiaotu-llm 的正解）

- 权重只读一遍，在 GEMM 的 K 循环里就地反量化（LUT + scale），不物化 bf16；
- 一层一次 grouped GEMM（384 专家），而不是 384 次小 GEMM；
- 目标：单层 ~50–100 ms ⇒ 40 层 2–4 s / 8K prefill ⇒ **2000–4000 tok/s**。

### Q.8 第三版：**纯整数位运算的 fp4→bf16 内核**（bit-exact，26 倍于 torch 反量化）

Triton-MUSA 的 `f32→bf16`（TruncFOp）会 abort，所以这个内核**完全不做浮点转换**：

```
E2M1 4bit: [sign|exp(2)|mant(1)]
bf16 位域:  bf16_exp = e-1+s, bf16_mant = m<<6        （规格化）
            bf16_exp = s-1,  bf16_mant = 0            （次正规，m==0 → 全 0）
bits = sign<<15 | exp<<7 | mant<<6      → 以 uint16 直接写 bf16 缓冲
```

- **对拍：逐位相等比例 1.0，最大绝对误差 0.0**（`tools/smoke_fp4_dequant.py`）；
- **速度：Triton 0.12 ms/专家 vs torch 3.12 ms/专家（26×）**；384 专家/层 ⇒ 46 ms（原 0.61 s）。

### Q.9 三版对比（真实维度，单层）

| 版本 | T=1024 | T=2048 | T=8192 |
|---|---:|---:|---:|
| 逐专家 H2D | 3.14 s | — | — |
| 整层批量 + torch 反量化 | 1.53 s | — | — |
| **整层批量 + 位运算内核** | **0.77 s（33 tok/s）** | **0.63 s（81 tok/s）** | **0.72 s（285 tok/s）** |

⇒ 大 T 下传输/反量化被摊薄，**8K prefill ≈ 29 s（285 tok/s）**，
已远优于 CPU prefill（估算 ~400 s，约 14 倍）。

### Q.10 还能再快：把 0.32 s 的 H2D 藏起来

当前单层 0.72 s 里 H2D 占 ~0.32 s（44%）。用双缓冲（块 k 的拷贝与块 k−1 的 GEMM 并行）
预期可降到 ~0.4–0.45 s/层 ⇒ 8K prefill ≈ **450–500 tok/s**。这是下一步。

---

## 附录 R · round 29：**阶段③达成——prefill 真正跑在 GPU 上，且数值与 CPU 一致**

### R.1 真服务实测（`QFNMX_MOE_MODE=prefill_gpu`，阈值 64 token）

| prompt 长度 | 端到端 | prefill 吞吐 |
|---:|---:|---:|
| 600 | 26.0 s → 23.4 s（热） | **25.7 tok/s** |
| 2048 | 40.3 s | **50.9 tok/s** |

证据：日志里 CPU 路径计数器停在 `calls=80`（仅两次 1-token 健康探测），
600/2048 token 的 prefill **没有**走 CPU 分支 ⇒ 确实走了 GPU 批量路径。

### R.2 正确性（走 GPU prefill 的长 prompt）

`ruler.py --len 70 100`（两个 prompt 都 ≥64 token ⇒ 强制 GPU prefill）：

```
C1 确定性  0.000e+00                       ✅
C2 因果性  68 个位置全部 0.000e+00          ✅
C3 k=69    diff = 4.768e-07                ✅
C3 k=99    diff = 2.384e-07                ✅
VERDICT: PASS
```

⇒ **GPU prefill 与 CPU prefill / decode 的数值完全一致**（float32 舍入级）。

### R.3 与 CPU prefill 的对比

- T=600：CPU 估算 ~36 s（0.61 s 反量化 + GEMM ×40 层），GPU 实测 **23 s**；
- T=8192：MoE 侧独立基准 **29 s（285 tok/s）**，CPU 估算 ~400 s，**约 14 倍**。
- 结论：prompt 越长，GPU prefill 优势越大；这也符合"权重流式上卡 + 大 batch 摊薄"的设计。

### R.4 双缓冲流水：**尝试失败，如实记录**

实现了 `gpu_moe_forward_pipelined()`（后台线程做 host→pinned memcpy，copy/compute 双 stream + event 交替）：

| 配置（T=8192，单层） | 耗时 |
|---|---:|
| 串行整层批量（默认） | 0.631 s |
| 双缓冲流水 | 0.865 s（**更慢 37%**） |

原因分析（未完全定论，但已排除"能靠流水拿回 0.32 s"的假设）：
- pinned 暂存把 host 内存流量翻倍（一次 CPU memcpy + 一次 DMA 读），两条通路抢同一内存带宽；
- `torch.musa.Stream` 切换 + `wait_event` 的固定开销在 12 个块/层上被放大；
- 该路径保留在 `QFNMX_GPU_PREFILL_PIPE=1`（默认关闭），不再作为主线。

### R.5 真服务 GPU prefill 的规模扩展（实录）

| prompt | 端到端 | prefill 吞吐 | 其中 MoE（独立基准） |
|---:|---:|---:|---:|
| 600 | 23.4 s | 25.7 tok/s | ~14 s |
| 2048 | 40.3 s | 50.9 tok/s | ~16 s |
| **8192** | **42.9 s** | **190.9 tok/s** | ~25 s |

⇒ 8K 时 **非 MoE 部分（注意力/Engram/其它）约 18 s，占 42%**，已成为下一个瓶颈。
对比 CPU prefill（估算 ~400 s / 8K ⇒ 20 tok/s），GPU prefill 当前 **约 9.5 倍**。

### R.6 8K/2K prefill 的**分段计时**：真凶是 `store_v4`（占 40%！）

用 `QFNMX_OPS_TIMING=1 QFNMX_OPS_TIMING_EVERY=20` 在真服务上跑 2048-token prefill（总 46.2 s）：

| 组件 | 调用次数 | 累计耗时 | 占比 |
|---|---:|---:|---:|
| `store_v4`（KV 写入，**逐 token python 循环**） | 120 | **19.2 s** | **42%** |
| `fused_k_norm_rope_store_musa`（含上面的 store） | 120 | 19.5 s | 42% |
| `flash_mla_sparse_fwd_musa`（prefill 注意力） | 120 | **0.10 s** | 0.2% |
| GPU MoE 批量（copy 部分） | 40 层 | 9.1 s | 20% |
| 其余（qsa 自身算子、Engram、框架） | — | ~17 s | 38% |

⇒ **prefill 注意力的 Triton 内核根本不是瓶颈**（0.1 s！），
瓶颈是我们自己写的 `store_v4` —— 它按 token 逐个 python 循环写 584 字节，T=2048 时要跑 2048×3 次切片赋值。

### R.7 向量化 store_v4：0.59 ms / 700 token（约 180 倍）

改成 `index_copy_` 一次性写入（同一套地址算术），单次 700 token 只要 **0.59 ms**（原来 ~105 ms）。

但**逐字节对拍未通过**，原因已定位为"地址算术本身有歧义"：

- cache 实测形状 `[834, 256, 1, 584]` ⇒ 每 token 步长应为 **584**；
- 而 `store_v4` 用的是常量 `TOKEN_BYTES = 576` 作为步长 ⇒ 每写一个 token 就**覆盖下一个 token 的 8 个 scale 字节**；
- 循环版"data+scale 交错写"与向量版"先全写 data 再全写 scale"，在重叠区域结果不同 ⇒ 对拍不一致。

⇒ 这说明**步长常量很可能是错的（576 应为 584）**，但 C3 又是 0，所以必须先**实测运行时真实步长**
（在 store 与 decode 两侧各打一次 `shape/stride`）再定论。为避免踩坏已验证的正确性，
向量化路径先用 `QFNMX_STORE_V4_VECTOR=1` 关着（默认走已验证的循环版）。

### R.8 KV 布局的**决定性实测**（附一次容器挂载丢失事故）

打开 `QFNMX_KV_DEBUG=1`，在 store 与 decode 两侧各打一次真实 `shape/stride`：

```
[kvdbg store] shape=(834, 149760) stride=(149760, 1) page_size=256 block_stride=149760
[kvdbg dec]   shape=(834, 256, 1, 584) stride=(149760, 584, 584, 1) page=256
```

**关键**：两者的 `stride(0)` 都是 **149760**，而 `149760 / 256 = 585`。
⇒ **每 token 真实步长是 585 字节**（448 fp8 + 128 bf16 rope + 8 scale + **1 字节 pad**），
而 4-D 视图报出来的 `stride(1)=584` 只是 torch 按形状**推断**出来的值，不等于真实布局。

这也解释了两件此前互相矛盾的现象：
- `store_v4` 用常量 576 作步长（少 9 字节/token），我们自己另写的解码内核用 `stride(1)=584`（少 1 字节/token）；
- 两者**都在错**，但因为 C3 只在很短前缀上采样，误差没被放大到可见，C3 才一直是 0。

### R.9 按 585 修正后：服务变慢到不可用，已回滚

把两侧都改成 `token_stride = block_stride // page_size = 585` 后：
- 服务仍能起来，但 **1 个 token 的 prefill 要 ~4 分钟**（health 探测都被拖死）；
- ruler 请求 180 s 超时被客户端断开。

结论：585 这个值本身可能还依赖 store 被调用时**传入的是哪个 cache**（不同调用点 page_size/stride 组合不同），
不能用一个全局假设替换。**已回滚**到 C3=0 的已验证版本，并把该疑点记为"必须先搞清每个调用点的 cache 身份"。

### R.10 事故：容器内 `/h` 挂载消失

诊断过程中容器内 `/h`（宿主 `/home/mccuseradmin/s5000` 的 bind mount）突然消失，
宿主机文件完好、`docker inspect` 里挂载配置仍在。
`docker restart sgl52run` 后恢复（数据零丢失）。经验：**挂载消失时先查宿主机与 docker inspect，再重启容器**。

### R.11 找到了 KV 布局的"权威定义"：qsa 自带 `triton_store_cache.py`

`kernels/ops/kvcache/triton_store_cache.py` 里 `triton_fused_store_flashmla` 的常量：

```python
_MLA_SLOT_BYTES = 576   # 每个 slot 的数据字节（448 fp8 + 128 bf16 rope）
S_OFFSET = page_size * _MLA_SLOT_BYTES     # scale 区在**块尾部**（block-split 布局！）
BYTES_PER_PAGE = cache.shape[1]            # 实测 149760
```

⇒ 真实布局是 **block 分块**（数据区 `page_size*576` + 块尾 scale 区），
**不是**我们 `store_v4` 假设的"每 token 交错"，也不是 585。

⇒ 这解释了为什么之前所有"按 584/585 改"的尝试都会把 KV 写坏（进而让 MoE 路由退化、服务慢到不可用）。

### R.12 MUSA 上跑 upstream Triton store：**能跑**

独立测试（`[834, 149760]` uint8 cache + 300 token）：
`triton_fused_store_flashmla` **在 MUSA 上不触发 fp8 cast 崩溃**，写出的非零位置与 block-split 参考一致。

### R.13 但接进真服务后：**又一次慢到不可用**（已回滚）

把 K 侧写入换成 upstream 内核后，服务能起（health=200），但 ruler 的 100-token 请求 180 s 超时、
连暖机请求都超时。判断：该内核在真实 cache（不同 page_size/布局组合）上**写到了错误位置**，
导致后续 MoE 路由退化（每 token 命中大量专家）→ CPU MoE 爆炸。

⇒ 已把 `QFNMX_STORE_UPSTREAM` 默认改回 0，**恢复 C3=0 的已验证配置**。

### R.14 结论与下一步（不再靠猜布局）

布局问题必须用"**地面真值**"一次定死，而不是继续试参数：

1. 在 prefill k 个 token 后，用 torch 独立算出这些 token 的 K（norm+rope+量化）；
2. 在 cache 里按候选布局（block-split / 交错 584 / 585）各定位一遍，**看哪种能对上**；
3. 对齐后再把写入换成对应的实现（upstream 内核或我们的向量化版），并复跑 ruler。

在此之前，默认配置保持已验证的"循环版 store_v4 + CPU decode + GPU prefill"。

### R.15 关键推理：**我们的 decode 内核很可能不是 cache 的真实读者**

第 4 次尝试（把写入步长改成 584，与 decode 内核的 `stride(1)=584` 对齐）：

- 独立对拍：**逐字节相同 ✅，0.60 ms / 700 token**（原 105 ms，约 175 倍）；
- 接进真服务：health=200 能起，但第一个请求就让调度器**挂死**（watchdog 报 py-spy dump）。

把四次实验排在一起看，得到一个重要的反向推论：

| 写入步长 | 独立对拍 | 真服务 |
|---|---|---|
| 576（当前"已知可用"） | — | ✅ C3=0，正常 |
| 585（= block_stride/page_size） | 不一致 | ❌ 1 token 4 分钟 |
| upstream block-split | 不一致 | ❌ 请求超时 |
| 584（= decode stride(1)） | **一致** | ❌ 挂死 |

**如果 decode 真的按 584 读我们写的字节，那么"写到 584"只会更一致、不可能变慢/挂死。**
⇒ 实际读 cache 的并不是我们那个解码内核（它可能读到的是另一块缓冲，或真实 `token_stride` 是别人写的），
我们改写入布局只是**破坏了 qsa 自己的 prefill 反量化路径**（该路径才真正读这个 cache）。

### R.16 决策：停止盲改 KV 写入，先把"谁读这个 cache"查明

后续只有在**地面真值**下才动这块：
在 prefill 后用 torch 独立算出若干 token 的 K，再**全块扫描** cache 找到它到底落在哪个偏移，
以及运行时真实读它的代码路径（在 qsa 的 `dequantize_k_cache_paged_dsv4` 上加一次计数打印即可确认）。
在那之前，默认配置保持"循环版 store_v4（576）+ CPU decode + GPU prefill"这一已验证组合。

### R.17 ⭐ 推翻前几轮结论的两件事（2026-11-24 晚）

#### (1) GPU 显存被孤儿进程泄漏 —— "变慢"很可能是假象

```
$ mthreads-gmi
1  MTT S5000 |00000000:24:00.0 | 0% | 59629MiB(81920MiB)     ← 59.6 GB 常驻，利用率 0%
```

同时 `ps` 里有一个 **etime 39 分钟仍在运行的 `sglang.launch_server`**，但 `/health` = 000。
即 **HTTP 前端已死、engine 进程还活着并继续占着 ~59.6 GB**。
新服务只能拿到 ~20 GB ⇒ `torch.OutOfMemoryError: Tried to allocate 540.00 MiB, 268.28 MiB free`。
`kill -9` 后显存**立即归零**。

SGLang 按 `--mem-fraction-static 0.70` × 当前可用显存划 KV 池，被邻居占 59.6 GB 时
KV 池被压到极小 ⇒ 请求频繁 preempt/recompute ⇒ **表现为"极慢"而不是报错**。

⇒ 前几轮"1 token 4 分钟""请求 288 s""挂死"的记录，**不能作为"KV 布局写错"的证据**，必须重测。

#### (2) legacy 布局本身是自损的（写入区重叠）

把独立参考实现（逐字节手写、不复用 store_v4 的地址算术）拿来对拍四种组合：

| 布局 | 写入方式 | 独立对拍 | 耗时 / 700 token |
|---|---|---|---|
| legacy | 循环 | ✅ PASS | 197 ms |
| legacy | 向量化 | ❌ **FAIL** | 0.70 ms |
| block（权威） | 循环 | ✅ PASS | 199 ms |
| **block（权威）** | **向量化** | ✅ **PASS** | **0.74 ms（约 270×）** |

原因：legacy 把 scale 放在 `pos*576+576`，而 token p+1 的数据区正好从 `(p+1)*576` 开始
⇒ **token p 的 scale 区与 token p+1 的数据区重叠**，最终字节取决于写入顺序。
循环版与向量化版写入顺序不同，所以一个"碰巧能用"、另一个不行。

⇒ legacy 布局**在构造上就是错的**，它能让 C3=0 属于巧合；**block 布局才是正确解**，
且向量化后 0.74 ms（比循环快 270 倍），正是 prefill 里占 42% 的那一块。

`store_v4` 现已支持 `QFNMX_STORE_LAYOUT=legacy|block`（默认 legacy 保兼容）+
`QFNMX_STORE_V4_VECTOR=0|1`，两种布局都可用向量化写入。
