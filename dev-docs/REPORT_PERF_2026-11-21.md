# 性能阶段性报告（Qwen3.8-Flash-Next MXFP4 @ MUSA S5000 ×2, TP=2）

日期：2026-11-21 · 端口 31004 · 树 `sgl-musa-0516` · 本地真源 `repos/xiaotu-sglang`

## 一、正确性基线（不可动摇）

启动命令（服务端）：

```
ENVFILE=tools/envs/correct.env  tools/launch.sh <tag> \
  --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer \
  --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1
```

`tools/envs/correct.env` 里的两条关键项：

| 变量 | 值 | 作用 |
|---|---|---|
| `QFNMX_MOE_CFG_MIN_M` | `32` | ≥32 的 M 强制下面那套 tile；小 M（decode）走自己的配置 |
| `QFNMX_MOE_CFG` | `128,32,32,4,8,2` | MXFP4 专家 GEMM 的 (BM,BN,BK,G,warps,stages) |
| `MCCL_PROTOS` | `2` | **必须** Simple；LL128/COLLNET_LL128/FCX 虽然快 26%，但数值错误 |

验证三道闸门（缺一不可）：

1. **自洽性** `tools/ruler.py`：C1 确定性 / C2 因果性 / C3 prefill↔decode ⇒ 全 0.0 PASS；
2. **因果性** `probe/causal_probe.py --ids ids_src.json 51 60` ⇒ `max|diff| = 0`；
3. **语义闸门**（新增，最重要）：真实源码 4294 token 让它总结，人看输出是否合理。
   ⚠️ 第 3 道是必需的：LL128 协议在前两道全 0 的情况下，输出退化成两个字。

## 二、当前性能（用户口径：真实源码 / 预热 2 / 5 次去最高最低均值）

| prompt tokens | prefill tok/s | decode tok/s |
|---:|---:|---:|
| 1700 | 2636 | 12.96 |
| 4096 | 3532 | 12.47 |
| 8192 | **3990** | 12.58 |

相对本会话起点（同一正确配置下的 1710 tok/s @4096）≈ **2.1×**。

## 三、性能都花在哪（`QFNMX_T=1` 事件计时，M=4096）

每层每段：`ffn 12.95ms · fullattn(QSA) 15.35ms · linattn(GDN) 6.16ms · prep 0.92ms`
⇒ 整段 prefill：MoE ≈ 54%、注意力 ≈ 35%、其它 ≈ 11%。

TP all-reduce 占 **24%**（`QFNMX_NO_AR=1` 上界实验：4096 时 3543 → 4679 tok/s）。

## 四、这个栈的天花板在哪（关键结论）

* `dev-docs/BUG_Triton_MUSA_fp8_MMA_2026-11-20.md`：Triton-MUSA 的 **fp8 `tl.dot` 只有
  0.5–3.4 TFLOPS**（数值正确但走降级路径），同机 **TileLang fp8 达 256–305 TFLOPS**。
* 我们的 MoE 走 `int4_w4a16`（权重 fp4、激活 bf16），`tl.dot` 是 bf16（Triton bf16 ≈ 100 TFLOPS），
  当前实测 ≈31 TFLOPS ⇒ 距 Triton 自己的 bf16 上限还有 ~3×。
* ⇒ **继续提速必须换 kernel（TileLang）**，调参已在 J17/J18 证明到顶。

## 五、已验证的负结果（别再重复试）

| 尝试 | 结果 |
|---|---|
| MXFP4 LUT gather → 整数位拼接 | 慢 4%（gather 走常量缓存，不是瓶颈） |
| down GEMM 单独配 tile | 无收益；且 down 的 BM 必须等于 up（共用对齐结果） |
| `QFNMX_QSA_TILE=0` / `QFNMX_GGN_TRITON=0` | 都更慢 |
| MCCL LL128 / COLLNET_LL128 / FCX | 快 26% 但**数值错**（总结退化成 2 字） |
| `MCCL_PROTO=LL` | 无效（MCCL 读的是 `MCCL_PROTOS` 位掩码） |
| `--enable-two-batch-overlap` | 需 `--enable-dp-attention`（非 EP 路径）⇒ 单请求无收益 |
| MTP 投机（默认参数） | draft 按 48 层构建 ⇒ 整个模型加载两遍，显存不够 |

## 六、MTP 现状（decode 的主要希望，但未打通）

已修 4 个移植缺口（详见 JOURNAL J21）：draft 架构映射、`own_quant_config`、
`pp_spec_stable_rows_enabled`、draft 图捕获回退。
**仍缺**：`QSAMTPSharedSparseIndices` 在整棵树里**没有构造点**（类在
`qwen_sparse_attn_backend.py:178`，无人 `set_mtp_shared_sparse_indices`），
导致 draft 前向走进 indexer 分支并报 `QSA backend did not provide indexer metadata`；
且 target 的 QSA layer_id 与 draft 的 layer_id(=0) 如何映射到同一 slot 需要确认上游语义。

## 七、下一步优先级

1. **TileLang MoE**（bf16 解包 + tensor core，目标 MoE ≤5 ms/层）：prefill 有望 5000+；
2. **GDN / QSA 注意力 kernel**（35%）：QSA indexer 已是 TileLang，GDN 仍是 Triton；
3. **MTP 打通**（decode 唯一大杠杆，目标 25–40 tok/s）：需要实现 sparse-index 共享的接线；
4. Simple 协议下 AR 仍占 24%：等/修 MCCL，或减少归约字节。
