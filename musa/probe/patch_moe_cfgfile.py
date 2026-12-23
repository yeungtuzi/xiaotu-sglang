"""把 Triton MoE 的配置覆盖改成"从文件读"（/home/mccuseradmin/tmp/moe_cfg），可热切换扫参。"""
import ast

F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py"
s = open(F).read()
if "QFNMX_CFGFILE" in s:
    print("already")
    raise SystemExit

old = '''def get_default_config(*args, **kwargs):
    import os as _os
    _cfg_out = _qfnmx_orig_default_config(*args, **kwargs)'''
new = '''_CFGFILE = "/home/mccuseradmin/tmp/moe_cfg"
_CFGF_CACHE = [None, None]


def _qfnmx_cfg_from_file():
    """读 /home/mccuseradmin/tmp/moe_cfg（"BM,BN,BK,GM,warps,stages"），按 mtime 缓存。"""
    import os as _os
    try:
        st = _os.stat(_CFGFILE)
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    if _CFGF_CACHE[0] == key:
        return _CFGF_CACHE[1]
    cfg = None
    try:
        txt = open(_CFGFILE).read().strip()
        if txt and not txt.startswith("#"):
            p = [int(x) for x in txt.split(",")]
            cfg = {
                "BLOCK_SIZE_M": p[0],
                "BLOCK_SIZE_N": p[1],
                "BLOCK_SIZE_K": p[2],
                "GROUP_SIZE_M": p[3],
                "num_warps": p[4],
                "num_stages": p[5],
            }
    except Exception:
        cfg = None
    _CFGF_CACHE[0] = key
    _CFGF_CACHE[1] = cfg
    return cfg


def get_default_config(*args, **kwargs):
    import os as _os
    _hot = _qfnmx_cfg_from_file()
    if _hot is not None:
        return dict(_hot)
    _cfg_out = _qfnmx_orig_default_config(*args, **kwargs)'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
open(F, "w").write(s)
ast.parse(open(F).read())
print("cfgfile override added")
