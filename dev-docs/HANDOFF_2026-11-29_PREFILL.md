# HANDOFF（2026-11-29 16:40）—— ds41f 单卡 prefill 结案，下一目标 decode

> 写这份 handoff 时会话正在收尾，用户要换新会话。**新会话请先读这一页**，
> 再读 `DS41F_PREFILL_RESULT.md`（结果/预算/已排除清单）与 `MUSA_PERF_PITFALLS.md` §25。

## 0. 一分钟摘要

| 项 | 值 |
|---|---|
| 目标 | ds41f 单卡 TP=1，T=8192 prefill 提速（达标线 2000 tok/s） |
| **结果** | **590.1 → 1002 tok/s（+70%）**，e2e **8.16–8.19 s**（三次独立进程复验；中位 ~1002） |
| 是否达标 2000 | **否**（缺口 2×）。硬件下限：MoE 权重 H2D 2372 ms（6.33 GiB/层×20 ÷ 53.1 GiB/s） |
| 唯一有效改动 | 稀疏 MLA 换 `_banded_sparse_mla_kernel`（HB=64 flash 分块 + 索引 gather + online softmax），`sparse_mla` 3254 → 984 ms |
| 数值 | 与 reference 等价（acc_max 5.1e-3 / acc_mean 8.3e-5，非有限值数量一致） |
| **下一目标** | **decode**（见 §6） |

## 1. 当前服务状态：**已重启并健康（`TAG=j426`，health=200）**

交班前已重启好，新会话可以直接 `quickcheck`。若你接手时 health≠200，按下法重启
（`TAG` 换新值即可）：

> 交班前最后观察到的一次 wedge：bench 期间 detokenizer 20 s 无响应
> （`Health check failed ... detokenizer for last 20 seconds`），进程还在但不响应 /health。
> 这是**已知的 wedge 模式**，处理办法只有一个：杀掉重起。

```bash
cd /root/lvllm/repos/xiaotu-sglang
# 杀掉旧进程（按 PID，不要 pkill -f）
python3 tools/rc.py --host --timeout 45 'docker exec sgl52run bash -c "
for i in 1 2; do for P in \$(ps -eo pid,args|grep -E \"[s]glang.launch|[s]glang::\"|grep -v defunct|awk \"{print \$1}\"); do kill -KILL \$P 2>/dev/null; done; sleep 5; done"'
# 启动（约 10–12 分钟到 health=200，中途 health=000 是正常的）
python3 tools/rc.py --host --timeout 45 'docker exec -d sgl52run env CED_REPLAY=1 TAG=j430 PINW=600 MEMFRAC=0.50 bash /h/launch_pf1.sh'
# 轮询
python3 tools/rc.py --timeout 50 'curl -s -m 20 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:31010/health'
```

## 2. 访问方式（2026-11-29 起变了，务必按新方式）

### 2.1 VPN（只有一条路：Xvfb 点 GUI，**密码已保存，点一下就行**）

```bash
Xvfb :99 -screen 0 1400x900x24 -nolisten tcp &
export DISPLAY=:99
LD_LIBRARY_PATH=/opt/apps/com.hillstonenet.secureconnect/files/lib \
QT_QPA_PLATFORM_PLUGIN_PATH=/opt/apps/com.hillstonenet.secureconnect/files/plugins \
setsid /opt/apps/com.hillstonenet.secureconnect/files/bin/HillstoneSecureConnect -style fusion &
sleep 10
import -window root /root/lvllm/tmp/vpn.png     # 可看：Connect 按钮在 (266,257)
xdotool mousemove 266 257 click 1
ip -br addr show tun0                            # 出现 200.125.x.x 即成功
```
> ⚠️ 前提：DSH 文件策略必须是 **danger-full-access**（workspace-write 下 Xvfb 写不了
> `/var/lib/xkb` 会 fatal，PTY 也拿不到）。见 `MUSA_PERF_PITFALLS §24` 的更正段。

### 2.2 远端命令：**直连开发机，不需要堡垒机**

```bash
ssh musa 'uptime'                 # ~/.ssh/config 里有，10.121.32.93，密钥 + ControlMaster 1h
python3 tools/rc.py --host '...'  # 宿主
python3 tools/rc.py '...'         # 容器 sgl52run（默认已改）
```
`tools/rc.py` 已改为**优先直连**（`RC_DIRECT=0` 可退回旧堡垒机 daemon，那条路现在不可靠）。

## 3. 关键文件（本机仓库 ↔ 容器路径）

| 本机 | 容器内 | 作用 |
|---|---|---|
| `tools/qfnmx_cpu_moe.py` | `/h/sglang-qsa/python/sglang/srt/layers/moe/qfnmx_cpu_moe.py` | MoE + 全部计时埋点（`OP_TIMING=1`） |
| `patches/qfnmx_musa_ops_j391.py` | `/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py` | `flash_mla_sparse_fwd_musa` 入口 |
| `patches/sparse_mla_kernels_j363.py` | `/h/shim/vllm/v1/attention/backends/mla/sparse_mla_kernels.py` | **`_banded_sparse_mla_kernel` 在这里** |
| `tools/put.py` | — | 上传（带 sha256 校验） |
| `tools/quickcheck.sh` | — | 健康 + 3 请求 + 全桶 dump，一条命令 |
| `/h/launch_pf1.sh` | — | 启动脚本（含 `EXTRA_OVERRIDE`） |
| `/h/probe/xts_env` | — | **热配置**（每次调用重读） |
| `/h/probe/mla_tune` | — | `warps stages dsplit nobranch band shadow HB BW band_warps`，生产 = `4 2 0 0 1 0 64 64 8` |

## 4. 生产配置（11 项热配置，别再乱动）

```
GPU_PREFILL_CHUNK=64      GPU_PREFILL_DEPTH=2(默认)   GPU_PREFILL_DOUBLE=1
BMM_CHUNK=64              DENSE_ALL=1                 MOE_FP8=1
MLA_HEAD_BLOCK=4          OP_TIMING=1(仅测分桶时)      PREFILL_GPU_MIN_TOKENS=64
MOE_FUSE=0                MOE_GSEL_STREAM=0            PHASE_TIMING=0
```
**这些是有硬约束的**：`CHUNK>64` 崩、`DEPTH>2` 崩、`BW=32` 崩、整层预取慢 8 倍。详见结果文档 §4。

## 5. 预算与残余（下一步要打的地方）

`dev_forward ≈ 8.07 s`（device）：
- **MoE 3938 ms（49%）**：`moe_dmawait` 1761 / gemm 640 / expand 320 / scatter 214；
  拷贝下限 2372 ms 是硬件墙（H2D 实测 53.1 GiB/s）。
- **MQALayer 2408 ms（30%）**：`attnbackend` 1071（`sparse_mla` 984）+ 投影 ~1337。
- **未归因残余 1726 ms（21%）**：**已确认是 GPU 上的活，不是 host**
  （`XTS_PROF=1` CPU 火焰表：整个 forward host 只花 1.53 s）。最可能在
  `alt_streams` 上的 hc_stats / routed-quant，或 MQALayer 之外的投影。
  → 想继续压 prefill 就打这里，**每次加 span 要 20 分钟**（改+重启+复验）。

## 6. ⭐ 下一目标：decode

用户已明确：prefill 到此为止，**下一个目标是 decode**。开工前请先确认口径（不要自己假设）：

1. **测什么**：qfn 还是 ds41f？单流还是并发？目标 tok/s 是多少？
   （本仓库 README 记录过 qfn 的历史最好：单流 31.0 / 并发 bs=192 695.6 tok/s；
   ds41f 的 decode 数据目前**没有**。）
2. **测法**：本仓库约定 `docs/BENCH_PROTOCOL.md` §2（`max_tokens=min_tokens=N` + `ignore_eos` + salt + warmup）。
   ds41f 这边另有一条铁律：**`/generate` 带 `max_new_tokens≥1` 可能进 decode 把服务搞 wedge**
   （`MUSA_PERF_PITFALLS §20`），prefill 只能 `bench_prefill.py`；
   真要测 decode 就必须正面解决这个 wedge。
3. **已知线索**（prefill 阶段顺带看到的）：
   - `CED_REPLAY=1` 的图回放让**冷启动多 52 s**（60.3 s vs 8.05 s）而吞吐不变 ⇒ decode 的 CUDA 图路径值得重看；
   - MoE 的 MoE 权重搬运在 decode（T 很小）会是**纯带宽墙**：每步都要搬活跃专家；
     qfn 线的做法是「权重全驻留 GPU」，ds41f 单卡装不下 ⇒ 先算清楚"每步必须搬多少"再谈优化；
   - `hc_stats_stream` / `moe_routed_quant_stream` 两个辅助流在 decode 下可能变成串行瓶颈。
4. **先做的一件事**：`/h/probe/xts_env` 里加一个 decode 专用的计时开关前，
   先确认 decode 走的是哪条路径（`_STEP`/`_CLS` 那套 `[step-t]`/`[cls-t]` 已经能用）。

## 7. 纪律（别重复踩）

- **不要用 `/generate` 校验 prefill**（§20）。
- **不要 `pkill -f`**；按 PID 杀。
- **远端命令 ≤90 s**；长的用 `docker exec -d` + 短轮询。
- **重启一次 ~10–12 分钟**，中途 health=000 正常；别在 5 分钟就下"起不来"的结论。
- **一次只改一个变量**；报数给区间/中位数，不给最好样本。
- 宿主有别的租户，load 14→46 波动，吞吐能差 30% ⇒ 报数必须带 load。
- **"我做不到"必须带沙箱前提**（今天因为没带，白等了 2.5 小时）。
