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
