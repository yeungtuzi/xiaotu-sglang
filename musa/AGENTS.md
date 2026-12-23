# AGENTS.md —— `musa/`（MTT S5000 / M1000 后端）

> 仓库根纪律见 [`../AGENTS.md`](../AGENTS.md)，workspace 铁律与错题本见 `/root/lvllm/IRON_RULES.md` 与 `/root/lvllm/USER_QA_LEDGER.md`。本文件集中记录 MUSA（`MP31` S5000 / `MP22` M1000）特有环境事实、硬件能力与运维纪律。

## 1. 上游移植纪律（MUSA GPU）

1. 本机是 **MUSA GPU**（`torch_musa`，Triton-MUSA）：**GPU 加速，但不是 CUDA、也不是 CPU**。
   - 移植上游代码时必须逐个检查：`is_cuda()` / `torch.cuda.*` / `cudaStream*` / sm90+ 专用 kernel / `flashinfer`、`cutlass`、`deep_gemm` 等 CUDA-only 依赖；
   - 正确做法：走 Triton-MUSA 或 `torch.musa` 等价实现，**绝不**退化成 CPU 路径（会慢 1–2 个数量级）；
   - 平台判定要用 `get_platform()`，不要用 `torch.version.cuda` 之类。
2. 任何“上游已经支持/已经优化”的结论，必须给出**上游出处**（PR / release / commit），并核对**本 fork 的基线版本是否包含它**。
3. ds41f 的上游事实（2026-11-27 核对）：
   - SGLang **Day-0 支持 DeepSeek-V4.1**（2026-09-08），集成 PR #38798，正式随 **v0.5.21**（2026-10-02）发布；
   - V4.1 代码位于 `srt/models/deepseek_v4.py` + `deepseek_v4_dspark.py`；
   - **v0.5.23**（2026-11-01）加入「decoder replay tail layers 走 CUDA 图」；
   - MUSA 上已实现**零分配图捕获**：`musa/patches/musa_graph_arena.py` + `musa/patches/musa_graph_alloc/` + `musa/probe/gcap_poc.py`（48 层小算子链 4.36→1.50 ms，2.90×），ds41f prefill 同样应走该机制而非以“MUSA 无图”放弃。

## 2. 目标与环境（硬事实，勿再“重新发现”）

> 两条模型线跑在**不同的容器与软件栈**上，**不要混用**。共同点：同一台开发机 `worker32093`（`10.121.32.93`，用户 `mccuseradmin`）；**只碰 GPU1/GPU2，严禁碰 GPU0**。

### 2.1 `qfn-mxfp4` 线（TP=2，全驻留 GPU）

| 项 | 值 |
|---|---|
| 容器 / 端口 | `sgltest` / 31000（`curl 127.0.0.1:31000/health`） |
| python | `/root/.virtualenvs/sglang-default/bin/python`（3.10.12，torch 2.9.0 MUSA） |
| sglang fork | `/home/mccuseradmin/s5000/sglang-qsa/python/sglang`（**非 git 仓库**，改动靠 `.bak_*` 备份） |
| 依赖 overlay | `/home/mccuseradmin/s5000/sgl_deps`；`PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python` |
| 模型 | `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（117 GB，MXFP4 专家 + FP8 其余） |
| 设备 | `MUSA_VISIBLE_DEVICES=1,2` |
| 启动 | `musa/scripts/launch_nocache.sh`（稳定）、`launch_fm2.sh`（fast MoE + 探针）；≈4–5 分钟到 ready |

### 2.2 `ds41f` 线（TP=1，单卡）

| 项 | 值 |
|---|---|
| 容器 / 端口 | `sgl52run` / 31010 |
| 软件栈 | 镜像 `xiaotu/sglang-musa52:v1`：torch **2.11.0.post2+musa5.2.0** + torch_musa 2.11；`python3.10`，`PYTHONPATH=/opt/py52` |
| ⚠️ torch 版本 | **必须用镜像自带 torch 2.11**；PyPI 的 torch 2.11 不能用（`libtorch_python.so` 不再导出 `handle_torch_function`，torch_musa 缺符号） |
| 模型 | `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（475.1 GiB） |
| 设备 | **只用 GPU1**（单卡 TP=1） |
| 启动 | `docker exec -d sgl52run env CED_REPLAY=1 TAG=... PINW=600 MEMFRAC=0.28 bash /h/launch_pf1.sh`；`ready to roll` 后还要数分钟才 `health=200` |
| 热配置 | `/h/probe/xts_env`（每次调用重读，改完无需重启）、`/h/probe/mla_tune`（生产 = `4 2 0 0 1 0 64 64 8`） |

### 2.3 访问方式

- 远端命令：`ssh musa '<cmd>'`，或 `python3 musa/tools/rc.py --host '<cmd>'`（宿主）/ `python3 musa/tools/rc.py '<cmd>'`（默认进容器）。直连开发机，不经堡垒机（`RC_DIRECT=0` 可回退）。
- VPN `tun0` 断开时：`Xvfb :99` + `HillstoneSecureConnect` + `xdotool mousemove 266 257 click 1`，出现 `200.125.x.x` 即恢复（详见 `../dev-docs/MUSA_PERF_PITFALLS.md` §24）。
- 单条远端命令控制在 **90 s 内**；长任务用 `docker exec -d` 后台跑 + 短轮询。

## 3. 硬件能力（**已实测/已反汇编验证**，禁止再凭直觉否定）

| 项 | 实测值 | 依据 |
|---|---:|---|
| FP8 峰值 | 1000 TFLOPS（厂商标称） | 厂商规格 |
| 厂商 fp8 GEMM 4096³ | **703 TFLOPS**（峰值 70%） | `musa/probe/fp8_orient.py` |
| 厂商 bf16 GEMM | 374–397 TFLOPS | 同上 |
| bf16 GEMV 有效带宽 | 1,278–1,297 GB/s（满带宽） | `musa/probe/fp8_bw.py` |
| Triton `tl.dot` fp8 / bf16 | 74 / 90–95 TFLOPS，**都发 SQMMA** | `musa/probe/tdot_sweep.py`、`musa/probe/asm_probe.py` |
| Triton fp8 + `num_stages≥3` | **非法访存崩溃**（后端 bug） | 同上 |
| libdevice | 存在：`/usr/local/musa/mtgpu/bitcode/libdevice.31.bc`（默认加载） | `MUSAOptions.extern_libs` |
| 捕获期分配 | **不支持**（连 `torch.empty(4)` 都失败） | 报告 §14 |
| 零分配图捕获 | **可用**：48 层小算子链 4.36 → 1.50 ms（2.90×） | `musa/probe/gcap_poc.py` |
| MXFP4→FP8 LUT 展开 | **0 误差**（6,553,600 元素） | `musa/probe/fp8_expand.py` |

## 4. 运维纪律

1. **只碰 GPU1/GPU2**；GPU0 属于其他 agent。
2. 杀 sglang 进程时：只在容器内、按**已核对的 PID** 杀；⛔ 禁止 `pkill -f`。
3. 远端：直连 `ssh musa`（`ControlMaster 1h`）或 `musa/tools/rc.py`；**单条命令保持在 90 秒内**，长任务用 `docker exec -d` 后台跑 + 短轮询。检查连接用 `ps -eo pid,args | grep -F 'ssh musa'`，不用 `pgrep -f`。
4. 每次改动都要有 `.bak_*` 备份；源码目录不是 git 仓库。
5. **外部构建契约**：`/root/lvllm/repos/tokenz/deploy/engine/build_xiaotu.sh` 与 `xiaotu-builder.sh` 会通过 `git archive HEAD musa/... dev-docs/repro/ar_cpp` 提取文件并调用 `musa/tools/build_musa_so.sh`；移动 `musa/tools`、`musa/patches`、`musa/src`、`musa/probe` 或 `dev-docs/repro/ar_cpp` 时必须同步更新 `tokenz` 脚本。
