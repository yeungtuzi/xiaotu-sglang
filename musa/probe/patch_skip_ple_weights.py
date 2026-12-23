"""PLE 关闭时跳过 PLE 权重（避免 load_weights 报 unsupported layout）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX skip ple weights" in s:
    print("already")
    raise SystemExit(0)
old = '''            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )'''
new = '''            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                import os as _os

                if _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
                    # QFNMX skip ple weights: PLE 关闭时不加载其权重
                    continue
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )'''
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("ple weights skip added")
