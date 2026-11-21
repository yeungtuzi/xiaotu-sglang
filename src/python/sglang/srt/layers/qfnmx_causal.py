"""QFNMX 因果性判据工具（跨模块共用，仅在 QFNMX_CAUSAL_DUMP=1 时生效）。

判据：同一段 prompt 只改**总长度**时，前 min(T1,T2) 行的任何中间张量必须**逐位相同**。
做法：按 (行数, 层号/观测点) 配对——行数 == L1 的调用存 CPU 缓冲，行数 == L2 的调用与之比对。
注意（血泪教训）：
  * 旧实现按 "L%02d_T%d.pt" 落盘且不含 rank/请求号 ⇒ TP=2 两 rank 互相覆盖；
  * 旧实现按 M 配对但**不带层号** ⇒ 会拿 layer0 的路由和 layer47 的路由比较，得出假结论。
"""

try:  # QFNMX_BUILD：确认运行中的进程加载的是哪一版源码（防 A/B 跑在旧代码上）
    import hashlib as _qc_h
    import os as _qc_o
    _qc_p = _qc_o.path.abspath(__file__)
    with open(_qc_p, "rb") as _qc_f:
        _qc_sha = _qc_h.sha1(_qc_f.read()).hexdigest()[:12]
    print("[QFNMX_BUILD] causal %s sha=%s" % (_qc_p, _qc_sha), flush=True)
except Exception:
    pass
import os

import torch

_STATE = {
    "on": os.environ.get("QFNMX_CAUSAL_DUMP", "0") == "1",
    "l1": int(os.environ.get("QFNMX_CAUSAL_L1", "51")),
    "l2": int(os.environ.get("QFNMX_CAUSAL_L2", "60")),
    # 每个 (site, 每行形状) 按**调用序号**配对：同一请求内同一点可能被调多次
    # （例如 stream.input 在每层的 attn/ffn 两处都会调用），只按 site 配对会
    # 拿"第 2 次调用"和"第 1 次调用"比，得出假结论（本项目已两次踩坑）。
    "buf": {},        # (site, shape) -> [tensor(L1) by ordinal]
    "nstore": {},     # site -> 已存个数
    "ncmp": {},       # site -> 已比较个数
    "rank": -1,
    "verbose_rows": os.environ.get("QFNMX_CAUSAL_ROWS", "1") == "1",
}


def _refresh_lens() -> None:
    """支持免重启改 L1/L2：文件内写 "51 52"，改完下一次调用即生效。"""
    try:
        mt = os.path.getmtime(_LENS_FILE)
    except Exception:
        return
    if mt == _LENS_MTIME[0]:
        return
    try:
        with open(_LENS_FILE) as f:
            a, b = [int(x) for x in f.read().split()[:2]]
    except Exception:
        return
    _LENS_MTIME[0] = mt
    if (a, b) != (_STATE["l1"], _STATE["l2"]):
        _STATE["l1"], _STATE["l2"] = a, b
        _STATE["buf"].clear()
        print("[CAUSAL] L1/L2 改为 %d/%d（缓冲已清）" % (a, b), flush=True)


def enabled() -> bool:
    return _STATE["on"]


def rank() -> int:
    if _STATE["rank"] < 0:
        r = 0
        try:
            import torch.distributed as cd

            if cd.is_initialized():
                r = int(cd.get_rank())
        except Exception:
            r = 0
        _STATE["rank"] = r
    return _STATE["rank"]


def cmp(site, tensor, *, streams: int = 4) -> None:
    """site: 观测点编号。按 (site, 每行形状, 请求内调用序号) 配对。"""
    st = _STATE
    if not st["on"]:
        return
    _refresh_lens()
    h = tensor
    if h is None or getattr(h, "dim", None) is None or h.dim() < 1:
        return
    try:
        if torch.musa.is_current_stream_capturing():
            return
    except Exception:
        pass
    rows = int(h.shape[0])
    if rows not in (st["l1"], st["l2"]):
        return
    if rows == 0:
        return
    cur = h.detach().float()
    cur = cur.reshape(cur.shape[0], -1) if cur.dim() > 1 else cur.reshape(-1, 1)
    shape = tuple(cur.shape[1:])
    key = (site, shape)
    if rows == st["l1"]:
        if st["ncmp"]:
            # 上一条请求已经比较过 ⇒ 这是新请求，序号归零
            st["ncmp"].clear()
            st["nstore"].clear()
            st["buf"].clear()
        st["buf"].setdefault(key, []).append(cur.cpu())
        st["nstore"][site] = st["nstore"].get(site, 0) + 1
        return
    idx = st["ncmp"].get(site, 0)
    lst = st["buf"].get(key)
    if not lst or idx >= len(lst):
        return
    ref = lst[idx]
    st["ncmp"][site] = idx + 1
    n = min(ref.shape[0], cur.shape[0])
    a = ref[:n].to(cur.device)
    diff = (a - cur[:n]).abs()
    d = float(diff.amax())
    nb = int((diff.amax(dim=-1) > 0).sum().item())
    w = int(cur.shape[-1])
    extra = ""
    if streams and w % streams == 0 and w >= streams:
        ps = [float(diff[:, k * (w // streams):(k + 1) * (w // streams)].amax())
              for k in range(streams)]
        extra = " perstream=" + ",".join("%.2e" % x for x in ps)
    print(
        "[CAUSAL] r%d S%s#%d rows=%d/%d maxdiff=%.3e diffrows=%d%s"
        % (rank(), site, idx, ref.shape[0], cur.shape[0], d, nb, extra),
        flush=True,
    )
    if 0 < nb < n and st["verbose_rows"]:
        rows_bad = (diff.amax(dim=-1) > 0).nonzero().flatten().tolist()
        print("[CAUSAL] S%s#%d 差异行=%s" % (site, idx, rows_bad[:20]), flush=True)


def capturing() -> bool:
    """是否处于图捕获期（捕获期禁止任何 .item()/.tolist()/D2H）。"""
    try:
        return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        return False
