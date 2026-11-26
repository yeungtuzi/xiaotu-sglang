# ds41f GPU prefill 状态（2026-11-26，xiaotu-sglang）

> 口径：真实服务、请求级端到端；T=8192 为 8192-token 单请求，warm 多次取中位。
> 机器：MTT S5000，MUSA 5.2，容器 sgl52run；TP=2 用 GPU1+GPU2（GPU0 不碰）。

## 1. 当前最优配置（默认启动）

```bash
bash /h/launch_ds41f_tp2.sh      # GPU=1,2 + TP=2
```

`launch_ds41f.sh` 已内置（可用 `PIN_WEIGHTS_GB=0 PIN_SCALES=0 SPLIT_FAST=0` 关闭）：

- `QFNMX_PIN_WEIGHTS_GB=200`：按层 pin 打包权重，DMA 直接读 pinned 源；
- `QFNMX_PIN_SCALES=1`：scale 压成 uint8 pinned 缓存；
- `QFNMX_SPLIT_FAST=1`：每层一次 argsort/bincount，逐专家切片，去掉 384 次隐式同步。

## 2. 实测吞吐（单请求，warm）

| T | e2e | tok/s |
|---|---:|---:|
| 2048 | 7.43 s | 275.6 |
| 8192 | 18.14 s | **451.6** |
| 8448 | 59.15 s | 142.8（多 chunk，慢路径） |
| 10240 | — | **崩溃（illegal memory access）** |
| 16384 / 32768 | — | **崩溃** |

- 起点 baseline（J-history）：8192 warm **217 tok/s**；当前 **451.6 tok/s（2.08×）**。
- 主机重启后（J225）cold 首次请求也从 45–58 s 降到 18.2 s（pin 惩罚消失，原因待确认）。
- ruler `--len 70 100`：**PASS**（C1/C2=0、C3_69=0、C3_99=2.98e-8）。
- 首次请求 cold ≈45–58 s（把 40 层、合计约 270 GiB 权重 pin 下来），之后稳定。

## 3. 成本账本（T=8192，TP=2，warm）

| 项 | 时间 | 说明 |
|---|---:|---|
| attention | ≈10.9 s（272–279 ms/层） | 线性于 T（≈34 µs/token/层） |
| MoE | ≈6.2 s（155 ms/层） | DMA ~60 + dequant/GEMM ~58 + host ~40 |
| 其他（norm/engram/allreduce 等） | ≈3.3 s | — |

attention 已排除：sparse MLA 内核（1.1 ms/次）、prep（0.2 ms）、mega（未调用）、
topk 后端（sgl-kernel/torch/TileLang 无差异）、投影（47–65 ms/层）。
仍未定位的 ~200 ms/层不在这几项里，下一步需要 kernel 级 profiler。

## 4. 已知问题

1. **长请求崩溃（T>8192，TP=2）**：`MUSA error: an illegal memory access`。
   已定位：
   - 与 MoE 无关（`QFNMX_MOE_SKIP=1` 仍崩）；
   - 与 chunk 大小无关（单 chunk 16384 也崩）；
   - **TP=1 下 12288 不崩**，故是 TP=2 特有；
   - 边界取决于「第二个 chunk 的新 token 数」：chunk2=256（8448）OK，chunk2=2048（10240）崩。
   - `MUSA_LAUNCH_BLOCKING=1` 下不崩 ⇒ 异步竞争型非法访存。
   - page size 被 dsv4 后端强制为 256，无法用 `--page-size` 规避。
2. **首次请求 slow pin**：270 GiB pin 需 45–58 s；生产应在启动后后台预热。
3. attention 的 ~200 ms/层 未归因（见上）。

## 5. 复现命令

```bash
cd /root/lvllm/repos/xiaotu-sglang
python3 tools/rc.py --host --timeout 60 'docker exec -d sgl52run bash -c \
  "nohup env TAG=x MINTOK=64 LOG=/h/probe/ds41f_x.log bash /h/launch_ds41f_tp2.sh >/dev/null 2>&1 &"'
# 等 health=200 后
python3 tools/rc.py --host --timeout 40 "docker exec sgl52run bash -c 'cd /h && PYTHONPATH=/opt/py52 \
  python3.10 -u bench_prefill.py --ids /h/ids_20k.json --len 8192 --port 31010 --repeat 3'"
```
