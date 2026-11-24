def gpu_moe_forward_fused(layer, hidden_states: torch.Tensor, topk_output):
    """GPU prefill：**融合 dequant+GEMM** 内核（J191 内核 78.2 ms/层 vs 逐专家 393 ms）。

    与 `gpu_moe_forward_bulk` 的差别：不再逐专家 `_materialize`(fp4→bf16) + 3 个 `F.linear`，
    而是按块搬上卡后，用两个 grouped Triton 内核（gate_up / down）一次算完，
    **全程不物化 bf16 权重**（那一步本身要写 ~13.4 GiB/层）。

    H2D 与计算的关系（J192 实测教训）：单缓冲 + 每块 `synchronize()` 会把
    DMA 与内核的**排队流水**打断，实测 2048 token 反而比 bulk 慢（22.5 s vs 20.5 s）。
    因此这里用**双缓冲 + 事件**：
      块 k：等 `ev[slot]`（上上块的 DMA 已读完 pinned）→ host→pinned → DMA→gpu[slot]
              → 记录 `ev[slot]` → 发内核（同一条流，天然有序）
    这样主机侧 memcpy 与前一块的**内核**并行，而 pinned 缓冲只在**两轮之后**才被覆盖。
    """
    from sglang.srt.layers.moe import qfnmx_fused_moe as FK

    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    E = int(layer.w13_weight.shape[0])
    I = int(layer.w2_weight.shape[-1]) * 2

    if T == 0:
        return torch.zeros_like(hidden_states)
    xb = x.to(torch.bfloat16)
    out32 = torch.zeros(T, H, dtype=torch.float32, device=device)

    tok, wts_s, seg, A = FK.build_segmentation(ids, wts, E, device)
    inter = torch.empty((A, 2 * I), dtype=torch.bfloat16, device=device)
    seg_cpu = seg.cpu().tolist()        # 每层**一次**同步

    s13_all = getattr(layer, "w13_weight_scale_inv", None)
    s2_all = getattr(layer, "w2_weight_scale_inv", None)
    chunk = int(os.environ.get("QFNMX_GPU_PREFILL_CHUNK", "32"))
    BM = int(os.environ.get("QFNMX_FUSED_BM", "64"))
    BN = int(os.environ.get("QFNMX_FUSED_BN", "64"))
    BK = int(os.environ.get("QFNMX_FUSED_BK", "64"))
    BH = int(os.environ.get("QFNMX_FUSED_BH", "64"))
    NS = int(os.environ.get("QFNMX_FUSED_STAGES", "2"))
    NW = int(os.environ.get("QFNMX_FUSED_WARPS", "8"))
    NWD = int(os.environ.get("QFNMX_FUSED_WARPS_DOWN", str(NW)))
    nslots = int(os.environ.get("QFNMX_FUSED_SLOTS", "2"))

    t_copy = t_gpu = 0.0
    k = -1
    for lo in range(0, E, chunk):
        hi = min(lo + chunk, E)
        row0, row1 = seg_cpu[lo], seg_cpu[hi]
        if row1 <= row0:
            continue                      # 本块无 token 命中 ⇒ 连搬都不用搬
        k += 1
        w13_host = layer.w13_weight[lo:hi]
        w2_host = layer.w2_weight[lo:hi]
        b13, b2 = w13_host.numel(), w2_host.numel()
        stages, gpus, evs = _fused_slots(b13 + b2, device, nslots)
        slot = k % nslots
        stage, gpu, ev = stages[slot], gpus[slot], evs[slot]

        tc = time.perf_counter()
        # 只有当这个槽**两轮前**用过时才需要等（第一轮为 None）
        ev.wait()                          # 事件未记录过时立即返回
        st13 = stage[:b13].view(w13_host.dtype).view(w13_host.shape)
        st13.copy_(w13_host)
        st2 = stage[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
        st2.copy_(w2_host)
        g13 = gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
        g13.copy_(st13, non_blocking=True)
        g2 = gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
        g2.copy_(st2, non_blocking=True)
        ev.record()                        # 标记"这块 pinned 已被 DMA 读完"
        t_copy += time.perf_counter() - tc

        # 尺度：int32 容器 / float8_e8m0 → [rows, cols/32] uint8（n-major，内核直接读）
        s13_g = FK.scale_to_u8(
            w13_host.reshape(-1, w13_host.shape[-1]),
            s13_all[lo:hi].reshape(-1, s13_all.shape[-1]),
        ).view(hi - lo, 2 * I, -1).to(device)
        s2_g = FK.scale_to_u8(
            w2_host.reshape(-1, w2_host.shape[-1]),
            s2_all[lo:hi].reshape(-1, s2_all.shape[-1]),
        ).view(hi - lo, H, -1).to(device)

        tg = time.perf_counter()
        seg_local = (seg[lo:hi + 1] - row0).contiguous()
        FK.moe_tile_launch(
            xb, tok[row0:row1], wts_s[row0:row1], seg_local,
            g13, s13_g, g2, s2_g, inter[row0:row1], out32,
            H, I, BM=BM, BN=BN, BK=BK, BH=BH, NS=NS,
            num_warps=NW, num_warps_down=NWD,
        )
        t_gpu += time.perf_counter() - tg

    if os.environ.get("QFNMX_MOE_TIMING") == "1":
        _BULK_TIMING["calls"] += 1
        _BULK_TIMING["copy"] += t_copy
        if _BULK_TIMING["calls"] % 10 == 0:
            print(f"[qfnmx fused] calls={_BULK_TIMING['calls']} copy={_BULK_TIMING['copy']:.1f}s "
                  f"issue={_BULK_TIMING['dequant']:.1f}s", flush=True)
        _BULK_TIMING["dequant"] += t_gpu       # 借用该字段记"发射内核"的主机侧时间
    return out32.to(hidden_states.dtype)