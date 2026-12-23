"""QSA 端到端校验：生产 q/k/v/indices 现算 torch 参考。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_QSA_REF" in s:
    print("already"); raise SystemExit(0)
anchor = "    return out\n"
start = s.index("def sparse_gqa_fwd_interface_triton(")
ret = s.index(anchor, start)
probe = '''    try:  # QFNMX_QSA_REF
        import os as _oqr

        if _oqr.environ.get("QFNMX_QSA_REF", "0") == "1":
            import torch as _tq

            _n = min(3, q.shape[0])
            _H, _D = q.shape[1], q.shape[2]
            _HKV = k.shape[1]
            _grp = _H // _HKV
            _errs = []
            for _i in range(_n):
                _idx = indices[_i]
                _idx = _idx[_idx >= 0].long()
                _qi = q[_i].float()
                _ki = k[_idx].float()
                _vi = v[_idx].float()
                if _grp > 1:
                    _ki = _ki.repeat_interleave(_grp, dim=1)
                    _vi = _vi.repeat_interleave(_grp, dim=1)
                _sc = _tq.einsum("hd,nhd->hn", _qi, _ki) * scale
                _p = _tq.softmax(_sc, dim=-1)
                _o = _tq.einsum("hn,nhd->hd", _p, _vi)
                _got = out[_i].float()
                _den = _o.abs().max().clamp_min(1e-6)
                _errs.append(float((_got - _o).abs().max() / _den))
            print(f"[QSA_REF] rows={q.shape[0]} H={_H} HKV={_HKV} D={_D} "
                  f"rel_first{_n}={[round(e, 5) for e in _errs]}", flush=True)
    except Exception as _e:
        print(f"[QSA_REF] fail {type(_e).__name__}: {_e}", flush=True)
'''
s = s[:ret] + probe + s[ret:]
ast.parse(s)
open(p, "w").write(s)
print("qsa ref probe installed")
