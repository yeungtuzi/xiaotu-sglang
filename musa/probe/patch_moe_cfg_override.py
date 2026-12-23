"""MoE(gptq_awq/mxfp4) 配置打印 + 环境变量覆盖，便于扫参。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_CFG" in s:
    print("already")
    raise SystemExit(0)
old = """    if (
        (use_int8_w8a16 or use_int4_w4a16)
        and block_shape is not None
        and block_shape[1] > 0
    ):"""
new = """    # QFNMX_MOE_CFG: 打印一次配置并支持环境变量覆盖（扫参用）
    _qfnmx_key = (str(config.get("BLOCK_SIZE_M")), str(config.get("BLOCK_SIZE_N")),
                  str(config.get("BLOCK_SIZE_K")), str(config.get("GROUP_SIZE_M")))
    if _qfnmx_key not in _QFNMX_MOE_CFG_SEEN:
        _QFNMX_MOE_CFG_SEEN.add(_qfnmx_key)
        print(
            "[QFNMX_MOE_CFG] M=%d N=%d K=%d E=%d topk=%d cfg=%s"
            % (A.shape[0], B.shape[2] - padded_size, A.shape[1], B.shape[0], top_k,
               dict(config)),
            flush=True,
        )
    _ov = os.environ.get("QFNMX_MOE_CFG", "")
    if _ov and (use_int8_w8a16 or use_int4_w4a16):
        try:
            _bm, _bn, _bk, _gm = (int(x) for x in _ov.split(","))
            config = dict(config)
            config.update(
                BLOCK_SIZE_M=_bm, BLOCK_SIZE_N=_bn, BLOCK_SIZE_K=_bk, GROUP_SIZE_M=_gm
            )
        except Exception as _e:
            print(f"[QFNMX_MOE_CFG] bad override {_ov!r}: {_e}", flush=True)
    if (
        (use_int8_w8a16 or use_int4_w4a16)
        and block_shape is not None
        and block_shape[1] > 0
    ):"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
# 加模块级集合与 os 导入
if "_QFNMX_MOE_CFG_SEEN" not in s.split("def invoke_fused_moe_kernel")[0]:
    i = s.index("import")
    s = s[:i] + "_QFNMX_MOE_CFG_SEEN = set()  # QFNMX_MOE_CFG\n" + s[i:]
    if "\nimport os" not in s:
        s = s[:i] + "import os\n" + s[i:]
open(P, "w").write(s)
ast.parse(s)
print("moe cfg print+override installed")
