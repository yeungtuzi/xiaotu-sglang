def _fused_slots(nbytes: int, device, nslots: int = 2):
    """融合路径的**双缓冲**暂存：pinned 主机缓冲 + 设备缓冲各 nslots 份。

    为什么必须双缓冲（J192 实测）：单缓冲时"下一块的 host→pinned 拷贝"会覆盖
    上一块 DMA 还没读完的内容 ⇒ 只能每块 `synchronize()`，而那会把
    DMA 与内核的排队流水打断：实测 2048 token 从 0.46 s/层 降到 0.16 s/层 的差别就在这。
    """
    key = (str(device), int(nbytes), int(nslots))
    st = _FUSED_SLOTS.get(key)
    if st is None:
        stages, gpus, evs = [], [], []
        for _ in range(int(nslots)):
            try:
                stages.append(torch.empty(nbytes, dtype=torch.uint8, pin_memory=True))
            except Exception:
                stages.append(torch.empty(nbytes, dtype=torch.uint8))
            gpus.append(torch.empty(nbytes, dtype=torch.uint8, device=device))
            evs.append(torch.musa.Event())
        st = (stages, gpus, evs)
        _FUSED_SLOTS[key] = st
    return st