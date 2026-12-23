"""给 Triton MoE 加配置覆盖（env QFNMX_MOE_CFG="BM,BN,BK,GM,warps,stages"）。

用法：QFNMX_MOE_CFG=64,128,64,1,8,3 → BLOCK_SIZE_M=64 ...
不设则行为完全不变。改的是 fork 的 fused_moe_triton_config.get_default_config。
"""
import ast, os

F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py"
s = open(F).read()
if "QFNMX_MOE_CFG" in s:
    print("already patched"); raise SystemExit

marker = "def get_default_config("
assert marker in s
wrapped = '''_QFNMX_CFG = os.environ.get("QFNMX_MOE_CFG", "")


def _qfnmx_forced_cfg():
    if not _QFNMX_CFG:
        return None
    p = [int(x) for x in _QFNMX_CFG.split(",")]
    return {
        "BLOCK_SIZE_M": p[0],
        "BLOCK_SIZE_N": p[1],
        "BLOCK_SIZE_K": p[2],
        "GROUP_SIZE_M": p[3],
        "num_warps": p[4],
        "num_stages": p[5],
    }


def get_default_config(*args, **kwargs):
    cfg = _qfnmx_forced_cfg()
    if cfg is not None:
        return dict(cfg)
    return _qfnmx_orig_default_config(*args, **kwargs)


'''
s = s.replace(marker, wrapped + "_qfnmx_orig_default_config = get_default_config_placeholder", 0)
# 先重命名原函数，再插入包装
s = s.replace(marker, "def _qfnmx_orig_default_config(", 1)
s = s.replace("_qfnmx_orig_default_config = get_default_config_placeholder", "")
s = s.replace("_QFNMX_CFG = os.environ.get", wrapped + "_QFNMX_CFG = os.environ.get", 0)
# 在重命名后的函数定义之后插入包装函数
idx = s.index("def _qfnmx_orig_default_config(")
# 找该函数结束（下一个顶格 def）
nxt = s.find("\ndef ", idx + 10)
assert nxt > 0
body = s[idx:nxt]
wrapper = body + """


def get_default_config(*args, **kwargs):
    import os as _os
    _v = _os.environ.get("QFNMX_MOE_CFG", "")
    if _v:
        p = [int(x) for x in _v.split(",")]
        return {
            "BLOCK_SIZE_M": p[0],
            "BLOCK_SIZE_N": p[1],
            "BLOCK_SIZE_K": p[2],
            "GROUP_SIZE_M": p[3],
            "num_warps": p[4],
            "num_stages": p[5],
        }
    return _qfnmx_orig_default_config(*args, **kwargs)
"""
s = s[:idx] + wrapper + s[nxt:]
open(F, "w").write(s)
ast.parse(open(F).read())
print("patched moe cfg override")
