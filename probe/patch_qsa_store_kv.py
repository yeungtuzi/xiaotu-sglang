"""QSA 后端改用 MUSA 现有 KV 写入 API（多行安全替换）。"""
import ast
import shutil

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"

try:
    ast.parse(open(DST).read())
except SyntaxError:
    shutil.copyfile(FORK, DST)
    print("restored broken file from fork")

s = open(DST).read()
if "QFNMX_KV_API" in s:
    print("already")
    raise SystemExit(0)
n = s.count("self.kv_layers.layer(layer.layer_id).store(")
s = s.replace(
    "self.kv_layers.layer(layer.layer_id).store(",
    "self.token_to_kv_pool.set_kv_buffer(  # QFNMX_KV_API",
)
# 注释会吞掉同行后续代码：把注释改成行尾安全形式（放到行末）
s = s.replace("set_kv_buffer(  # QFNMX_KV_API", "set_kv_buffer(")
open(DST, "w").write(s)
ast.parse(s)
print("replaced store sites:", n)
