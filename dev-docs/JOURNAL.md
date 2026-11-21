# 实验日志（append-only，本地为真源）

约定：每条记录写 **日期 / 目的 / 单变量 / 命令 / 判据 / 结果 / 结论 / 下一步**。
所有数字必须可复现；尺子文件与配置文件名写全。

---

## 2026-11-21 12:45  J1 · 复现非因果 + 定位到 layer0（不经过 decode）

**目的**：用「同前缀不同总长」的 prefill logprob 判据复现故障，并用进程内逐层比对找出第一处分歧。

**单变量**：无（建立基线）。配置 = 历史"能跑"配置
`tools/envs/hist.env` + CLI `--page-size 64 --disable-radix-cache
--mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768
--cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1`，
另加 `QFNMX_CAUSAL_DUMP=1 QFNMX_CAUSAL_L1=51 QFNMX_CAUSAL_L2=60`。
启动到 READY = **83 s**（比旧记录的 4–5 min 快得多，因为 decode 图只捕获 bs=1）。

**命令**
```
ENVFILE=tools/envs/hist.env ENVS="QFNMX_CAUSAL_DUMP=1 QFNMX_CAUSAL_L1=51 QFNMX_CAUSAL_L2=60" \
  bash tools/launch.sh causal3 --page-size 64 --disable-radix-cache \
  --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1
python3 tools/wait_ready.py --logname causal3
python3 tools/runpy.py probe/causal_probe.py --files data/ids_src.json -- ids_src.json 51 60
```

**结果**

| 判据 | 值 |
|---|---|
| 客户端 logprob：L1=51 vs L2=60 的前 49 个位置 | **max\|diff\| = 1.21e+01**（❌ 严重非因果） |
| 逐层（进程内，两个 rank 各算各的）L-1 = embedding 输出 | **maxdiff = 0.000e+00，diffrows=0** ✅ |
| L00 = 第 0 层输出 | **maxdiff = 2.96e-01，diffrows=51** ❌ |
| L00 四个 stream 的差 | 3.2e-4 / 1.6e-2 / **2.96e-1** / 3.55e-2 |
| rank0 与 rank1 | 完全一致（同样的 maxdiff）⇒ **不是 TP 通信问题** |

**结论（实测）**

1. 故障**确实存在**且可用纯 prefill 判据复现（不需要 decode、不需要参考模型）。
2. **embedding 是因果的**；第一处分歧在 **layer 0**（`layer_types[0] = linear_attention`，即 GDN 层）。
3. 两个 rank 的偏差**逐位相同** ⇒ 病灶在单卡内部的层内计算，不在 all-reduce/all-gather。
4. 旧交接文档 §8 的 "L00–L23 逐位一致 / L24–L47 缺文件" 是**落盘实现缺陷造成的伪影**：
   旧 dump 用 `L%02d_T%d.pt` 命名，无 rank、无请求号，TP=2 两个 rank 会互相覆盖同一路径。

**下一步（单变量）**：在 layer0 内部按"自定义 kernel"逐个关掉做 A/B：
HC_TRITON / GGN_TRITON / NO_FUSE_QUANT / QSA_TILE（layer0 是线attention，理论上与 QSA 无关，留作对照）。

---

## 2026-11-21 12:52  J2 · 病灶在 layer0 的 MoE（输入逐位相同、输出不同）

**单变量**：无（在 J1 基线上加子阶段探针）。

**新增探针**（`src/.../qwen4_exp.py`，env `QFNMX_CAUSAL_DUMP=1`）：
layer0 的 4 个子阶段 —— 1000 归一化后 / 1001 linear_attn 后 / 1002 FFN 入口 /
1004 FFN prepare 后 / 1003 FFN 出口。

**结果（r0 与 r1 完全相同）**

| 观测点 | maxdiff（前 51 行，L1=51 vs L2=60） |
|---|---|
| L-1 embedding | 0 |
| L1000 HC 归一化后 | 0 |
| L1001 GDN(linear_attn) 后 | 0 |
| L1002 / L1004 FFN 入口 | 0 |
| **L1003 / L00 FFN 出口** | **2.959e-01** |

⇒ **MoE 输入逐位相同，输出不同**。这是首次在**无 dump 文件、无跨 rank 覆盖、同层配对**的条件下
拿到的干净证据（旧报告 §58 曾接近此结论，但配对方法有缺陷）。

**下一步**：MoE 内部逐级（路由 / 对齐 / GEMM1 / 激活 / GEMM2 / 合并）。

---

## 2026-11-21 12:56  J3 · 融合 silu+quant kernel **不是**病灶（离线）

`probe/kt_fused_quant.py`：`sglang_per_token_group_quant_8bit(fuse_silu_and_mul=True)`
在 (M, width) = (51..2048, 640/1280) 上，前 51 行跨总行数**逐位相同**；
且 `FOO` 分支从未启用（生产 `QFNMX_NO_FUSE_QUANT=1` 默认、且 `use_fp8_w8a8=False`）。
⚠️ 顺带发现：`width=640`（即 n2=320, groups=2.5→3）时该 kernel 输出 **nan**
—— 但生产不走它（MoE 是 int4_w4a16 单精度反量化路径），故与本故障无关，记为潜在缺陷。

**结论**：§65–§73 那条"量化 kernel 奇数 group"的线索**与当前故障无关**。

---

## 2026-11-21 12:58  J4 · 路由 gate **不是**病灶；但发现"同层配对"必须显式做

`probe/kt_router.py`：`fused_topk` 的 softmax 分支（生产的实际分支）在
M=51/60/204/512 上前 51 行 ids/weights **逐位相同**且与 torch 参考一致 ✅。
`sigmoid` 分支有真 bug（`musa_topk_sigmoid` 的 `shared_expert_gate_output` 位置收到 float 1.0 ⇒
TypeError），但生产不走该分支（`correction_bias is None` 时本应走它 ⇒ **若将来启用 sigmoid 门控会直接崩**，记录待修）。
`mate.moe_fused_gate` 在 `num_expert_group=1` 时直接报错（512>128 上限），生产同样未用。

**重要方法论修正**：最初的探针只按 M 配对，导致"layer0 的路由"与"layer47 的路由"相比，
得出"路由完全不一致"的假结论。加入 `qfnmx_layer_ctx`（model 层循环广播当前层号）后，
同层配对结果为：**layer0 路由逐位一致**，layer1 起不一致（因为 layer0 输出已经不同）。

---

## 2026-11-21 13:00  J5 · 对齐（moe_align_block_size）契约成立

`probe/kt_align2.py`：用随机 E=8/block=4 与**手写 torch 参考实现**逐字段对照，
`sorted_token_ids / expert_ids / num_post` **完全一致** ✅（包括哨兵填充、空专家不占块）。
⇒ 对齐不是病灶（旧报告 §50 的"越界"结论可正式关闭）。
（注：首次 `kt_align.py` 报"block 跨多专家"是我自己 harness 的过滤顺序 bug，已由 kt_align2 修正。）

---

## 2026-11-21 13:07  J6 · ★ MoE 分块配置不同 ⇒ layer0 因果性不同

用 `QFNMX_MOE_CFG_MIN_M=0` 把所有 M 强制到同一份 tile 配置，单变量扫描：

| 配置 (BM,BN,BK,GM,warps,stages) | 客户端 max\|diff\| | layer0 FFN 出口 L103 |
|---|---:|---:|
| 默认（按 M 自动选，hist） | 13.4 | 2.96e-01 |
| 16,32,32,1,4,2 | 6.84 | **0.0 ✅** |
| 16,64,32,1,2,2 | 6.84 | 0.0 ✅ |
| 32,64,32,4,4,3 | 9.18 | 7.67e-02 |
| 32,128,32,4,4,3 | 5.94 | — |
| 64,64,32,8,4,3 | 5.82 | 1.02e-01 |
| 128,64,32,8,8,3 | 8.55 | — |

⇒ **同一个输入、同一个路由、同一个对齐，仅仅换 tile 配置，layer0 的 MoE 输出就从"逐位一致"
变成"全部不一致"** ⇒ MoE kernel（`fused_moe_kernel_gptq_awq` + MXFP4 LUT 反量化）存在
**配置相关的数值错误**，而不是"随长度变化的逻辑错误"。

**含义**：整条 `QFNMX` 优化链的性能数字都建立在这个 kernel 上；这也是"51 token 能用、54+ 崩"
的机制（不同 M 落到不同 tile，错误量级不同）。

---

## 2026-11-21 13:20  J7 · cfg16 下 layer0 完全因果，但 layer1 输入归一化崩（差异行恰好 = 前 9 行）

固定 cfg16 后，layer0 的 5 个观测点全部 = 0（含 FFN 出口）✅；但：

```
[CAUSAL] L1010（layer1 的 _prepare_attn_stage 之后）rows=51/60 maxdiff=1.511e+00 diffrows=9
[CAUSAL] L1010 差异行=[0,1,2,3,4,5,6,7,8]      ← 恰好是 T2-T1 = 60-51 = 9 行，且是**前 9 行**
```

layer1 的输入（= layer0 输出）已逐位相同，却在 `attn_boundary.prepare`（HC 残差流/stage 读取）
之后出现"前 9 行不同"。`QFNMX_HC_TRITON=0`、`QFNMX_GGN_TRITON=0`、两者都关，**都不能消除**
（L1010 仍 1.51），⇒ 嫌疑在 `layers/layer_boundary/*` 的残差流/行传输（`row_transport` /
`residual_stream` / stage prepare）里的**偏移量**逻辑，极可能与"chunk 起点"或"pad 行"有关。

**下一步（下个会话第一步）**：在 `attn_boundary.prepare` 内部再切一刀
（`stream_of` / `row_transport` / `residual/stream.py`），并把 offset 相关变量打出来
（`query_start_loc`、`prefix_lens`、`num_token_non_padded`、pad 后行数）。
