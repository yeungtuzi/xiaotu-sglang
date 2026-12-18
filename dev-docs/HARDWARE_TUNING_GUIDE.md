# 硬件特化调优与迁移重标定开发手册（GPU+CPU 混合推理 · DS41F CUDA/A100 栈）

> **阅读对象**：后续接手开发、性能调优或将本项目迁移到新服务器 / 新 GPU / 新 CPU / 新模型权重的 Agent 与工程师。
> **核心原则**：本项目在 `a100/` 下沉淀的大量默认值都是针对**本机实测硬件边界**强特化的产物，**不能当作跨机器通用常数直接照搬**。更换任一硬件组件或模型权重版本时，必须对照本文逐项识别并重新标定。

---

## 1. 当前参考硬件画像与性能物理边界

截至 `2026-12-18`（Phase 3 定版），[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)、[patch_xiaotu_moe_zen4.py](../a100/patch_xiaotu_moe_zen4.py)、[cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py) 与 [ds41f_a100_adaptive_dspark.json](../a100/ds41f_a100_adaptive_dspark.json) 的默认值均围绕以下物理环境标定：

| 维度 | 当前基准硬件规格 | 对系统参数与性能的直接决定作用 |
|---|---|---|
| **GPU 算力与显存** | `2× NVIDIA A100-PCIE-40GB`（`sm_80`，`GPU1 + GPU2`，`HBM2e 1.55 TB/s`，实际可用 `38.78 GiB/卡`）；`GPU0` 常驻辅服务（`Qwen4-35B-A3B` `:8701`，仅余 `67 MiB`） | 单卡放不下模型全套非 MoE 权重 + 有效热池，必须 `TP=2`；单卡仅挤出 `~16.11 GiB`（`46 槽/层`）给 4-bit MXFP4 热专家池；任何测试严格禁止初始化 `GPU0` 上下文 |
| **GPU 片间互联** | PCIe 4.0 x16 `SYS`（跨 Socket，**无 NVLink、无 P2P**） | 每步 40 层约 **80+ 次** NCCL AllReduce 仅片间往返延迟就占 **`~10–14 ms/step`**；必须禁用 Custom AllReduce（`--disable-custom-all-reduce`），且无法靠换 `EP` 降通信惩罚 |
| **CPU 架构与核心** | `2× AMD EPYC 9654`（`Zen 4`，共 **192 物理核** = `2×12` CCD × 8 核，SMT 关闭，指令集含 `AVX-512BF16/VBMI/VNNI`） | 必须 `-march=znver4` GCC 16.2 编译；每 Rank 预留 1 核专职 H2D（`95` worker/rank）；SwiGLU 向量化 + BF16 硬件转换直接决定小批延迟 |
| **内存与 NUMA 拓扑** | `~1.5 TiB DDR5`，**`NPS=4`**（8 个 NUMA Node：`Node 0..3` 在 Socket 0，`Node 4..7` 在 Socket 1） | 权重分片按 Node 分布以吃满 DDR5 通道；**硬编码假定** `TP0->Node 0`、`TP1->Node 4` 取 H2D 专用核；OS 页缓存若不释放会直接挤爆加载卡所在 `Node 0/4` |
| **存储 I/O** | `/dev/md1p1` RAID5 NVMe（非 Optane 低延迟盘） | 不能把 94 GiB/rank Engram 放盘按需读（实测 `+48%` 8K Prefill 退化）；走 4 线程 `O_DIRECT + preadv` 一次性高速拉进宿主 THP 大页 |
| **模型与权重格式** | `DeepSeek-V4.1-Flash-1214`（40 MoE 层，`E=384`，`K=6`，`I=2304`，`swiglu_limit=10.0`；Bundled DSpark `gamma=5`；双宿主 Engram 表 `94.4 GiB/rank`） | 不同权重版本的路由分布差异极大（`1017` 种子在 `1214` 上初始命中率仅 `20.6%–22.6%`，重采 `1214` XTUP v2 + 注水分配升至 **`60.81%`**） |

> **当前硬件物理上限参考**：`c=1` 单流 Decode 实测 ~`53 ms/step` 中，CPU MoE 占 `~13–18 ms`、80+ 次 PCIe `SYS` AllReduce 占 `~10–14 ms`、GPU Attention/Shared/Draft/同步占 `~18–22 ms`。已非常接近 `2× PCIe A100` 的硬件物理下限（约 `38–42 ms/step`），因此后续不建议继续写收益 `< 2–4%` 的 GPU 小融合算子；但如果**迁移到单卡大显存（≥72–80 GB）或 NVLink/更高带宽 DDR5 平台**，收益天花板会彻底打开。

---

## 2. 硬件特化参数总表（按子系统分类）

### 2.1 CPU 线程池、NUMA 亲和性与微内核编译（`xiaotu_moe`）

| 参数 / 代码位置 | 当前特化值 | 依赖的硬件/系统条件 | 换硬件后的失配症状 | 换机重标定方法 |
|---|---|---|---|---|
| `XIAOTU_MOE_THREADS`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)） | **`95`**（TP=2，每 socket 96 核扣去 1 个 `h2d_core`） | 物理核数 `96/socket`、`TP=2`（每 rank 独占 1 socket）、SMT 关闭、无其他 CPU 满载伴生服务 | 若新机核数更少（如 64 核 `TP=2` 只剩 `31–32` 核/rank）继续填 `95` 会 **3× 线程超订（oversubscription）**，屏障延迟暴涨数倍；若开启 SMT 则误用超线程争抢 AVX-512 端口 | 按 `每 rank 独占物理核数 - 1` 为上限，在真实并发 Rank 数下扫描 `75% ~ 100%` 物理核（如 `64/72/80/84/88/95`），取 `T=3, 6, 12` 最快且稳的值 |
| `target_node` H2D 专用核映射<br>（[patch_xiaotu_moe_zen4.py](../a100/patch_xiaotu_moe_zen4.py)） | `int target_node = (world_ > 1) ? ((rank_ % 2) * 4) : -1;` | **强耦合本机 NPS=4（8 NUMA 节点）且 `GPU1` 挂在 `Node 0`、`GPU2` 挂在 `Node 4` 的物理拓扑** | 若新机为 `NPS=1`（总共仅 2 个 Node `0, 1`）、或四卡多节点、或 GPU 挂在 `Node 2/6`，`target_node=4` 查找不到对应节点会静默回退到全局最后一个核（甚至跨 Socket 驱动 H2D） | 换机先跑 `nvidia-smi topo -m` 与 `cat /sys/bus/pci/devices/*/numa_node` 确认每张 GPU 直连 NUMA 节点号，把映射改写或环境变量化；单卡 `TP=1` 走 `-1`（本地最佳）即可 |
| `XIAOTU_MOE_SPIN_IDLE_US`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)） | **`2000`**（2.0 ms） | 实测两层 CPU MoE 调用之间的 **GPU+AllReduce+Engram 空窗期约 `0.5–1.5 ms`** | **设太小（如历史 `500 µs`）**：每层空窗超过 `500 µs` 后 95 个 worker 全部退入 futex 睡眠，下层重新系统调用唤醒，**实测 40 层 `T=3/6` 拖慢 +9 到 +25 ms/step**；**设太大（如 `>= 5000 µs`）**：请求间歇期多占空转核甚至抢占 Python/OS；**若未休眠**则空载占满 100% CPU | 实测单层 GPU+通信间隔 `gap_us`（`XIAOTU_CD_TIMING=1` 看 `rest` 或反推层间隙），将 `SPIN_IDLE_US` 设为 **`1.5× ~ 3× max_interlayer_gap`**（常见 `1500–3000 µs`），并通过模拟 `gap_us` 微基准与停跑 2s `/proc/<pid>/stat` 空载 CPU `< 2%` 双重验收 |
| `XIAOTU_MOE_SHARD_HUGEPAGE`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)） | **`0`**（关闭分片大页） | EPYC 9654 + 本版内核在 `T=3` 随机冷专家访存下的 TLB / 预取行为（与 Engram 独占大页池分开） | 在本机设为 `1` 时离线微基准实测 `T=3` 劣化 **`+2.4 ms/step`**（`0.612` vs `0.551 ms/L`）；但在部分 Intel / 其他内核或特定 `NPS` 下关闭反而可能掉速 | **严禁凭直觉定 `0/1`**！每次换 CPU/内核/大页配置都必须用离线 TP 并发微基准对 `0` vs `1` 跑 `T=3, 6, 12` 实测 A/B |
| `XIAOTU_MOE_RESERVE_H2D_CORE=1`<br>`XIAOTU_MOE_NO_AUTO_EP=1`<br>`XTS_CPU_INT8_ACTIVATION=1`<br>（`MIN_TOKENS=160`） | 分别设为 `1 / 1 / 1`（阈值 `160`） | 专核驱动 CUDA Tile-Ring H2D 避免与 95 路 MoE 争核心；`T>=160` 触发 `AVX512-VNNI` (`_mm512_dpbusd_epi32`) | 无 VNNI CPU 开 INT8 可能走回退模拟路径；无独立 H2D 核心且 GPU 侧靠纯异步零拷贝时预留 1 核收益变小 | 查 `/proc/cpuinfo` flags（是否含 `avx512_vnni`），无 AVX512-VNNI 时测试关掉 `XTS_CPU_INT8_ACTIVATION=0` |
| 编译目标与 SM 架构<br>（[build_xiaotu_moe_zen4.sh](../a100/build_xiaotu_moe_zen4.sh)、[patch_xiaotu_moe_zen4.py](../a100/patch_xiaotu_moe_zen4.py)） | GCC `16.2.0` `-march=znver4 -mtune=znver4`；NVCC `compute_80,sm_80`；AVX-512BF16 (`_mm512_cvtneps_pbh`) + AVX-512F `fast_exp_ps` | AMD Zen4 EPYC + NVIDIA A100 SM80 + GCC 16 向量生成质量 | 换到旧 CPU（无 AVX512BF16/VBMI）会在运行期触发 `SIGILL`；换到 Intel AMX（Sapphire/Granite Rapids）不重编则用不到 AMX/适合该微架构的调度；换 SM89/SM90/SM120 只用 `sm_80` 无法发挥新 Tensor Core（如 FP8/FP4 原生指令） | Zen5 改 `-march=znver5`；Intel AVX512+AMX 参考 `amx_gemm.cpp` 与 `-march=sapphirerapids`；GPU `compute_80` 按目标卡改为 `sm_89/sm_90/sm_100/sm_120`；非 AVX512BF16 机器中补丁 `#if defined(__AVX512BF16__)` 已自带标量回退 |

---

### 2.2 GPU 显存预算、热专家池、XTUP v2 与 PCIe DMA 节流

| 参数 / 代码位置 | 当前特化值 | 依赖的硬件/模型条件 | 换硬件/换模型后的失配症状 | 换机重标定方法 |
|---|---|---|---|---|
| `XTS_MEM_FRAC`<br>`XTS_KV_TARGET_TOKENS`<br>`XTS_KV_FIXED_RESERVE_GB`<br>`XTS_DRAFT_GPU_RESERVE_GB`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)、[cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py)） | `0.83` / `1048576` / `0.55` / `3.45` | **按单卡 `40 GB`（`38.78 GiB` 可用）精细抠账**：主非 MoE `8.43` + Draft `4.01` + Tile-Ring `0.84` + KV `2.3` + CUDA Graph `2.17` + 热池 `16.11`（46 槽/层）+ 余量 `4.49 GB`（18K Prefill 峰值压到剩 `843 MiB`） | 若新卡显存更小（如 24GB）直接设 `0.83 + 1M KV` 会 OOM 或热池退化为 0；若新卡显存更大（80GB/96GB/141GB）却仍沿用旧 `KV=1M` 和 `TP=2`，会浪费大量显存没塞进热池；若长上下文更大（如 64K prefill 峰值）需保留更多 headroom | 按显存预算恒等式重算：<br>`热池可用 = total * MEM_FRAC - 非MoE - Draft - TileRing - KV_reserve - Graph - Prefill峰值冗余（>= 3.5~4.5 GB）`。<br>并在最重 `chunked_prefill_size` 下压测，保证峰值后仍余 `>= 300 MiB` |
| `XTS_HOT_SEED_TABLE` & `XTS_HOT_DUMP_SEED_PATH`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)、[cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py)） | 自动优先读 `/home/user/lvllm/tmp/pin_1214/expert_pin_freq_1214.bin`（XTUP v2），不存在则回退 `1017` v1 表 | **强绑定具体模型权重 Checkpoint 与业务分布**（`DS41F-1214` vs `1017`） | 跨权重版本沿用旧表会导致冷启动命中率腰斩（实测 `1017` 种子在 `1214` 上初始仅 `20.6%–22.6%`，而采集的 `1214` XTUP v2 达 `60.51%–60.81%`） | 每次**更换模型权重或主要业务域**时，开启 `XTS_HOT_DUMP_SEED_PATH` 跑一轮覆盖代码/散文/推理/重构的代表性流量，生成新 XTUP v2 表后重启验证冷启动命中率 |
| `XTS_HOT_NONUNIFORM`<br>`XTS_HOT_MIN_SLOTS`<br>`XTS_HOT_MAX_SLOTS`<br>（[cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py)） | `1` / `max(1, avg_s//2)`（本机 `22`）/ `round(avg_s*1.75)`（本机 `80`） | 依赖于 **XTUP v2 真实各层计数分布** 与 **单层 HBM/CPU 收益差**；本机各层偏度差异大，注水算法分出 `33..59` 槽 | 若误用假均匀或错误权重的 XTUP v2 会把宝贵槽位分偏 | 只要是真实的同分布 XTUP v2 表即可自动自适应；可在离线用实测频次检查每层分配是否集中在 `[avg*0.5, avg*1.75]` 合理区间 |
| W-TinyLFU 换槽 DMA 节流：<br>`XTS_HOT_DECODE_POLL_STEPS`<br>`XTS_HOT_MAX_SWAPS_PER_POLL`<br>`XTS_HOT_BURST_MAX_SWAPS_PER_POLL`<br>`XTS_HOT_BURST_FLOOR` / `DROP` / `COOLDOWN`<br>（[cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py)） | `8` 步 / `8`（常态）/ `20`（突发）/ `0.42` / `0.08` / `2` 轮 | 依赖 **单专家体积（本机 TP=2 约 `8.96 MiB`）** 与 **PCIe H2D 有效带宽** | 若迁往 **TP=1（全宽单专家 ~18 MiB）或 PCIe 3.0 慢总线**，一次换 20 个会变成 `360 MiB` 阻塞（类似 Phase 2.0 曾经 `cap=48, floor=0.58` 引发 `-10.8%` 抖动）；若迁往 **PCIe 5.0 / NVLink-C2C（Grace Hopper/GB200）** 则可大幅放宽上限加快切题收敛 | 算好单轮突发 PCIe DMA 占用：`burst_cap * expert_MiB / H2D_GBps << 步耗时`（控制单次 poll DMA 在 `< 5–10 ms` 内），并核查 `[xts-hot-decode]` 的 `cum_swaps` 不发生持续高频抖动 |
| `XTS_TILE_E=48` | `48`（Tile-Ring 约 `0.840 GiB/卡`） | `2` 槽双缓冲 Tile-Ring 大小与 A100 SM 填充效率的权衡 | 显存更小卡（`24 GB` 等）需降至 `24–32` 省出 ~0.4 GiB | 根据单卡空闲显存按 `16/24/32/48` 调节 |

---

### 2.3 多卡拓扑（`TP` vs `EP` vs `DP`）与片间互联

| 参数 / 架构选择 | 当前特化值 | 依赖的硬件/模型条件 | 换机后的典型误判 | 换机决策准绳 |
|---|---|---|---|---|
| `--tp-size 2` + `--disable-custom-all-reduce`<br>（[launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)） | `TP=2`，强制禁用 Custom AllReduce 走 NCCL | `2× 40 GB` PCIe `SYS`（不支持 P2P 内存直接访问） | 1）**换成 NVLink / NVSwitch 服务器**还保留 `--disable-custom-all-reduce`，会错失 custom P2P 核降低 30–50% AR 延迟的机会；<br>2）**换成单卡 `72–80+ GB`（H100/A100-80G/SM120-72G/H200）** 却仍强拆 TP=2，白白支付 80+ 次 AllReduce（~10–14 ms/步） | 1）单卡显存 `>= 72–80 GB` 且双路 CPU 无需跨机聚合时，**优先 `TP=1`**；<br>2）多卡之间 `nvidia-smi topo -m` 显示 `NV#`（有 NVLink/P2P）时，**去掉 `--disable-custom-all-reduce`** |
| 为何当前不把 `TP=2` 换成 `EP=2` | 保持纯 `TP=2`，**不启用 `EP=2` 或 `DP-Attention + EP`** | `DS41F-1214` 每 token 仅激活 **`K=6`** 个路由专家 + `2× 40 GB` 显存墙 | 误以为 EP 能减少 AllReduce（实测均仍需 **~80 次**片间集合通信：`TP+EP` 仍要 Attn+MoE A2R；`DP+EP` 变为 Dispatch+Combine），且 `K=6` 下 EP=2 在 CPU 端二项倾斜会导致 `max(k0,k1)` 均值升至 ~3.94（拖慢 ~31%），`DP` 则导致 Attention/Shared/Draft 复制撑爆至 `~20–23 GB` 挤压热池 | 仅当满足 **三者其一** 时才值得重新评估 EP/DP：**卡数 `>= 4–8` 且有 NVLink**、**大并发 `BS >= 16`（吞吐优先而非单流）**、或 **模型 `Top-K >= 16` 使 EP 负载较均衡** |

---

### 2.4 投机解码（DSpark）、Context Recall 与 Prefill 参数

| 参数 / 代码位置 | 当前特化值 | 依赖的硬件/模型条件 | 换机后需重标定理由 | 换机重标定方法 |
|---|---|---|---|---|
| [ds41f_a100_adaptive_dspark.json](../a100/ds41f_a100_adaptive_dspark.json) | `BS 1–2 → k=6`<br>`BS 3–7 → k=4`<br>`BS ≥ 8 → k=1 (bypass)` | CPU MoE 随 `T` 的斜率 vs GPU Draft 模型步耗时 + 80 次 AR 固定成本 | 若换用 **单卡 SM120 / 更强单流 CPU 或更大带宽 GPU**，高 batch 下 verify 斜率不同，`k=4→1` 拐点可能在 `BS=12` 或 `BS=4`；反之慢 CPU 可能在 `BS=6` 就该切 `bypass` | 用 [sps_profile_a100.py](../a100/sps_profile_a100.py) 对新机各 `BS` 采集步时并做 PAV 保序拟合，重新标定 `buckets` |
| `XTS_DSPARK_TRUNCATE`<br>`XTS_DSPARK_RECALL` | `0.25` / `1` | 纯 GPU 紧凑校验截断（高置信度门限）；`ds41f` 投机头信心校准特性 | 更换模型权重版本若 draft 信心头校准漂移，高 threshold 会错杀可接受 token | 新权重先用 `0.25` vs `0.0` 对比一次 `accept len` 与端到端 tok/s |
| `SGLANG_DSPARK_FOLDED_SAMPLING` | **保持默认 `AUTO`**（不强开 `2 / FORCE`） | `DeepseekV4.1` TP Markov head 带有 `supports_sharded_greedy=True` | 若强设 `FORCE (2)` 会关闭 `sample_block_greedy_fused`，拖慢 `T=0` 贪心解码（在日志可观察到） | 除非未来给 sharded greedy 补全 in-graph sampling，保持 `AUTO` 即可 |
| `XTS_CHUNKED_PREFILL_SIZE`<br>`XTS_PREFILL_DECODE_INTERVAL`<br>`XTS_COPREFILL`<br>`XTS_GPU_PREFILL_MIN_TOKENS` | `8192` / `16` / `1` / `64` | 40GB 显存 18K Prefill 峰值剩 `843 MiB`（`16384` 分块需更大显存余量）；GPU TC vs CPU AVX512-VNNI 速度比 | 大显存卡可升至 `16384` 减少一次分块同步；`XTS_COPREFILL` 会在首轮预热自动标定新机 `f_gpu(T)` 比例 | 若预留显存 `>= 7 GB` 可试测 `XTS_CHUNKED_PREFILL_SIZE=16384`；`f_gpu(T)` 无需手调，关注 `[xts-calib]` 日志即可 |

---

### 2.5 存储、宿主机内存与系统运维

| 参数 / 机制 | 当前特化值 | 依赖的硬件/系统条件 | 换机注意要点 |
|---|---|---|---|
| `--weight-loader-drop-cache-after-load`<br>（[patch_drop_cache_default.py](../tools/patch_drop_cache_default.py)） | **默认 `True`** | 权重文件 `475 GiB` 远超单个 `192 GiB` NUMA Node，不释放页缓存会把 `Node 0 / Node 4` 堵到剩 `< 1.1 GiB` | **建议所有大模型主机保留开启**；仅在整机内存远大于模型（例如 2 TB + 小模型且需频繁冷重启缓存文件）时考虑 `--no-weight-loader-drop-cache-after-load` |
| `XTS_ENGRAM_FAST_LOAD=1`<br>`XTS_ENGRAM_FAST_LOAD_THREADS=4` | `4` 线程 `O_DIRECT` | NVMe RAID5 并发队列深度；需 4KB 对齐且目标文件所在文件系统支持 `O_DIRECT` | 高并发 PCIe 5.0 NVMe RAID0 可压测升至 `8`；若测试容器在不支持 `O_DIRECT` 的虚拟文件系统（如某些 tmpfs/overlayfs）上跑，`load` 失败时临时设 `0` |
| 服务生命周期与伴生卡防护 | `a100-ds41f-8700.service`（`GPU1+2`），`GPU0` 跑 `:8701` | 本机物理 GPU 分区策略 | 新机如无 `GPU0` 占用，调整 `launch_a100_ds41f.sh` 的 `GPU_DEVS`；重启始终通过 `systemd`（严禁 `pkill -f`） |

---

## 3. 换硬件 / 换模型后的 6 步标准迁移重标定 Playbook

以后迁移到任意新机器或新权重时，**严禁直接套用本机数字或盲目重启服务调参**，按以下 6 步依次标定：

1. **Step 1 · 硬件拓扑与指令集摸底（1 分钟）**：
   - 运行 `nvidia-smi topo -m`、`lscpu`、`numactl --hardware`、`df -Th`，查清：GPU 数量/单卡显存/SM 架构、是否有 NVLink、各 GPU 对应的物理 `NUMA node`、物理核数与 CCD 数、是否支持 `avx512_bf16 / avx512_vnni / amx`、NVMe 形态。
2. **Step 2 · 重编匹配目标微架构的 C++/CUDA 算子**：
   - 修改 [build_xiaotu_moe_zen4.sh](../a100/build_xiaotu_moe_zen4.sh) 的 `-march/-mtune` 与 NVCC `-gencode`；检查 [patch_xiaotu_moe_zen4.py](../a100/patch_xiaotu_moe_zen4.py) 的 `target_node` 是否匹配新机 GPU→NUMA 亲和；编译后必过非饱和区精度对拍（`rel_l2 < 1e-4`）。
3. **Step 3 · 纯 CPU 离线间隙微基准（锁定 `THREADS` / `SPIN_IDLE_US` / `SHARD_HUGEPAGE`）**：
   - 模拟新机并发 Rank 数，在 `CPU MoE` 调用之间插入接近真实 GPU+AllReduce 的间隙（如 `700 µs`，换 Faster GPU 可测 `300–500 µs`），三维扫描：
     - `XIAOTU_MOE_THREADS`（`75%..100%` 物理核）
     - `XIAOTU_MOE_SPIN_IDLE_US`（`500 / 1500 / 2000 / 3000 / 5000`）
     - `XIAOTU_MOE_SHARD_HUGEPAGE`（`0` vs `1`）
   - 验收判据：`T=3, 6, 12` 均无 futex 唤醒尖刺，且停跑 `50–200 ms` 后进程 CPU 占用回到 `< 1–2%`。
4. **Step 4 · 拓扑与显存配额重算**：
   - 若单卡 `>= 72–80 GB`，优先用 `TP=1` 消灭 AllReduce；若 `TP>=2` 且有 NVLink，移除 `--disable-custom-all-reduce`。
   - 按 §2.2 公式更新 `XTS_MEM_FRAC`、`XTS_KV_TARGET_TOKENS` 与 `XTS_TILE_E`，确认 Graph 捕获后与 `16K/18K` Prefill 峰值均不 OOM。
5. **Step 5 · XTUP v2 采样重制与热池自适应验证**：
   - 开启 `XTS_HOT_DUMP_SEED_PATH`，用代表性请求（代码 + 散文 + 推理 + 结构化/重构）跑满 `> 100K` 样本生成新版 XTUP v2 种子表，验证 `_plan_per_layer_hot_slots` 按层注水分布及冷启动命中率。
6. **Step 6 · DSpark 分桶重标定与端到端回归验收**：
   - 若新机步时斜率改变，用 [sps_profile_a100.py](../a100/sps_profile_a100.py) 更新自适应 DSpark 阈值；最后跑完单流、并发、`Context Recall`、`18K Prefill` 与停流 10s 空载 CPU 检查。

---

## 4. 本机实测已证伪的反模式（踩坑速查）

| 反模式 | 直觉误区 | 本机实测真相 | 对应出处 |
|---|---|---|---|
| 无脑设 `XIAOTU_MOE_SHARD_HUGEPAGE=1` | 大页减少 TLB miss，总是更快 | 在 EPYC 9654 `T=3` 下实测从 `0.551` 退化到 `0.612 ms/L`（**`+2.4 ms/step`**），已改回默认 `0` | [launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh) |
| 保守设 `XIAOTU_MOE_SPIN_IDLE_US=500` | 设小点省电、防止占满 CPU | `500 µs < 700 µs` 层间 GPU 间隙，导致 **每步 40 层次次 futex 休眠唤醒**，改回 `2000` 后 `T=3/6` 降 `9–25 ms` 且空载 CPU 仍仅 `0.5–1.5%` | 第 2 步微基准与实测 |
| `2× 40GB` 把 `TP=2` 换成 `EP=2` | EP 只通信本卡命中的专家，能少 AllReduce | 实测通信次数仍在 **80 次/步**，且 `K=6` 下 EP=2 造成 CPU 二项分布倾斜（`+31%` 拖尾）；`DP+EP` 还会让 Attention/Draft 复制占爆显存、热池腰斩 | `deepseek_v4.py` 源码审计 |
| 把旧模型 `1017` 种子表直接用到 `1214` | 同家族小版本升级，热点专家应该差不多 | `1017` 种子在 `1214` 冷启动仅 **`20.6%–22.6%`**，重采 `1214` XTUP v2 + 注水达 **`60.81%`**（`+38.25 pp`） | `prod_8700.log` 与 XTUP v2 检验 |
| 调高 W-TinyLFU 激进换槽参数（`floor=0.58, cap=48`） | 命中率掉一点就多换专家上 GPU | 每 4 步搬 `432 MiB` 引发 PCIe DMA 拥堵，导致 `c1_code_greedy` 掉速 **`-10.8%`**；收敛至 `floor=0.42, poll=8, cap=8/20` 后转正 | [cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py) |
| 强开 `SGLANG_DSPARK_FOLDED_SAMPLING=2` | 把所有采样都折进 CUDA Graph 肯定更快 | 强开 `FORCE` 会禁用 `supports_sharded_greedy` 的 `sample_block_greedy_fused` 路径，拖慢贪心分支 | `dspark_draft_sampler.py` |
