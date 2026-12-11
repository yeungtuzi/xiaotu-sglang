# Prompt 池交付报告 — Looped MTP draft 训练用

| 文件 | 条数 |
|---|---:|
| `pool/final/train.jsonl` | **44,055** |
| `pool/final/val.jsonl` | **5,945** |
| 合计 | **50,000** |

纯 prompt，不含任何 response；response 与隐状态由 qfn 现场生成。

下游参数：`max_seq_len=2048`、`max_new_tokens=256` ⇒ prompt 上限 1700 tok。

## 1. 用户 4 项要求验收（9/9 PASS）

| 要求 | 结果 |
|---|---|
| ① messages 末条严格为 `user`，无空/半截 assistant·tool 消息 | ✅ |
| ② tools 统一 OpenAI function schema，无工具样本不带该字段 | ✅ |
| ③ 已过滤无法自包含的死胡同 prompt | ✅ |
| ④a 元数据齐全：`sample_id` / `source` / `domain` / `variant` / `est_prompt_tokens` | ✅ |
| ④b `domain` ∈ {ai_infra, linux_porting, general_eng} | ✅ |
| ④c `variant` ∈ {short(≤400), long(>400)} | ✅ |
| ④d `source` ∈ {real_dsh, agy_real, external} | ✅ |
| ④e val 按会话维度切分，train/val 提问零交叉 | ✅ |
| 长度 ∈ [50, 1700] tok | ✅ |
| 消息级去重，重复消息 0 条 | ✅ |

## 2. 形态覆盖矩阵

### 消息结构 shape

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| single | 35,155 | 79.8% | 4,790 |
| multi | 7,332 | 16.6% | 938 |
| tools+multi | 1,269 | 2.9% | 176 |
| tools+single | 299 | 0.7% | 41 |

### 任务类型 category

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| reasoning | 13,567 | 30.8% | 1,801 |
| math | 9,563 | 21.7% | 1,267 |
| code | 8,423 | 19.1% | 1,162 |
| multiturn | 6,624 | 15.0% | 893 |
| tools | 5,878 | 13.3% | 822 |

### 语言 lang

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| en | 38,780 | 88.0% | 5,300 |
| zh | 5,233 | 11.9% | 642 |
| ar | 22 | 0.0% | 1 |
| ru | 16 | 0.0% | 1 |
| ko | 3 | 0.0% | 0 |
| ja | 1 | 0.0% | 1 |

### 领域 domain

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| general_eng | 40,197 | 91.2% | 5,486 |
| ai_infra | 3,389 | 7.7% | 392 |
| linux_porting | 469 | 1.1% | 67 |

### 长度分档 variant

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| short | 30,146 | 68.4% | 4,072 |
| long | 13,909 | 31.6% | 1,873 |

### 来源 source

| 取值 | train | 占比 | val |
|---|---:|---:|---:|
| external | 43,399 | 98.5% | 5,918 |
| real_dsh | 620 | 1.4% | 26 |
| agy_real | 36 | 0.1% | 1 |

## 3. 长度分布

train：p10=61 / p50=156 / p90=1042 / max=1700 tok

## 4. 覆盖缺口（如实记录）

| 缺口 | 现状 | 原因 |
|---|---|---|
| 真实工程 prompt | 683 条（1.4%） | 原始 10,023 条经自包含过滤剩 7,808，去重后唯一提问仅 2,912 —— goal 自主推进的同一 Objective 回放上千次（单条最高 1,025 次重复），有效多样性只有数百条 |
| 中文 | 约 11% | 公开中文源多为英译/混杂，已采 evol-instruct-chinese 补 5,862 条 |
| ai_infra / linux_porting | 3,263 + 395 条（8.3%） | 来自 GitHub issues（sglang/vllm/TensorRT-LLM/triton/pytorch/zephyr）与真实会话 |
| 带 tools | 1,568 条 train（3.6%） | Hermes-FC 全集仅 997 条；另用 40 组 DSH 真实 schema 构造 4,928 条后经去重保留 |
| 多语种（ja/ko/ru/ar） | <50 条 | 公开源几乎不含，部署场景若需须另行采集 |

## 5. 代表抽样（10 条）

### 1. `tools` / `tools+single` / `en` / `general_eng` / 939 tok / `external`
- `tools`（1 个）：getWearableData
- `system`：You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to…
- `user`：I have been actively monitoring my fitness regime using my SmartFit wristband, and I'm looking to aggregate the collected data from the past week onto…

### 2. `tools` / `tools+single` / `en` / `general_eng` / 1332 tok / `external`
- `tools`（2 个）：aggregate_campaign_metrics, generate_optimization_suggestions
- `system`：You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to…
- `user`：Our marketing team has recently concluded several advertising campaigns across different channels, and we need to deep-dive into their effectiveness. …

### 3. `tools` / `tools+multi` / `zh` / `linux_porting` / 840 tok / `external`
- `tools`（8 个）：schedule_list, job_list, get_goal, web_fetch, schedule_delete
- `system`：You are a helpful assistant.
- `user`：reunion.exe因为是全功能的所以有些应用逻辑如果不对可以查查它的（我不需要移植reunion.exe）
- **`user`（末）**：把 Reunion Lite 原生 Qt/Linux 启动器做到真正可玩：移植 runprep（准备 Run\\ 目录、spawn.ini、地图/模组/overlay），用 Wine（Proton ARM64）启动 gamemd.exe 加载所选任务包/地图，退出后回写设置；参考目录中全功能 Reunion.exe 的开源实现（READM…

### 4. `tools` / `tools+multi` / `zh` / `ai_infra` / 810 tok / `external`
- `tools`（8 个）：schedule_list, job_list, get_goal, web_fetch, schedule_delete
- `system`：You are a helpful assistant.
- `user`：反而原来我特别关注的内存带宽（纯cpu decode的瓶颈）反而变得不那么关键
- **`user`（末）**：即使已经饱和，也要有：  H2D bytes/token（prefill）； DMA busy%； GPU1/2 实际 PCIe 宽度/代际（x16？Gen4？）； 每 chunk 触达的 unique (layer, expert) 数。 否则无法判断是“驻留不够”还是“chunk 太小/重复上传”。 ------ pcie4.0 x1…

### 5. `reasoning` / `multi` / `zh` / `ai_infra` / 692 tok / `real_dsh`
- `system`：You are a helpful assistant.
- `user`：【主目标(用户 2026-10-01 设定,第 2 版)】在 vllm-xtu-moe 的 CPU prefill 路径上实现 **W4A8(int8 激活 / AVX512-VNNI)**,拿回 **≥1.5×**(目标 2×)性能,并证明精度与现状(fp32 FMA)基本同级。\n\n【为什么这…
- **`user`（末）**：而项目自己的结论文档早就写过这句(345 = 天花板,GPU 更值得做 ✓)⇒ 我的五次实测独立复现了他 ----你不要老是循环论证我很生气，你那是什么时候的结论跟现在是一回事吗？

### 6. `reasoning` / `multi` / `zh` / `ai_infra` / 560 tok / `real_dsh`
- `system`：You are a helpful assistant.
- `user`：Agent c92306a2-61c2-435e-92b1-3df19a510fa4 sent a message:  R38「简档」审计结论：**FAIL**（被审文件 scripts/serve_ds41.sh，md5 a4f9ae2af12b3e6678fe7affdabfb91e，1 行改动…
- **`user`（末）**：另外，到底怎么压住显存的增长？没办法吗

### 7. `multiturn` / `multi` / `en` / `general_eng` / 1001 tok / `external`
- `system`：You are a helpful assistant.
- `user`：Give me simple example on how to use nodejs to render html page using express , and mongo db and also save form resoponse to mongodb using mongoose
- **`user`（末）**：Also write the html and folder structure

### 8. `tools` / `multi` / `en` / `general_eng` / 1265 tok / `external`
- `system`：You are an expert in composing functions. You are given a question and a set of possible functions.  Based on the question, you will need to make one …
- `user`：Hey, you know, I can't even remember my own name these days! Can you remind me about my details from the 'Retrieve Own User' tool?
- **`user`（末）**：I'm really interested in the Japanese language these days, specifically about Kanji characters. Can you tell me more about the Kanji character '水' using the 'Get Kanji De…

### 9. `reasoning` / `single` / `zh` / `general_eng` / 207 tok / `external`
- `system`：You are a helpful assistant.
- `user`：你能提供一个使用 XML 文件的 Java 程序，其中包含品脱和加仑的特定转换值，以将给定体积的液体转换为加仑吗？你的解决方案应该包括多个步骤，比如使用给定的代码片段从 XML 文件中读取值并使用 Java 计算转换。请确保 XML 文件具有以下结构和格式，如 [XML data] 所示。 [XML…

### 10. `reasoning` / `single` / `zh` / `general_eng` / 183 tok / `external`
- `system`：You are a helpful assistant.
- `user`：欢迎来挑战谜题！你准备好考验你的推理技能了吗？我有一个给你解密的秘密代码，但要警告你，这可不容易。该代码由字母和数字混合组成，但你必须遵循特定的模式才能破解它。第一个字符必须是一个字母，第二个字符必须是一个质数。从那里开始，每个后续的字符必须在字母和数字之间交替出现，字母必须是元音字母，而数字必须是…

## 6. 复现
```bash
harvest.py harvest2.py harvest_gh.py harvest_tools.py harvest_real_tools.py
pool_finalize.py   # 清洗+形态配额+会话隔离
verify_pool.py     # 9 项验收
```