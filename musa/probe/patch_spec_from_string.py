"""SpeculativeAlgorithm.from_string：非字符串（惰性兜底/未设置）视为 NONE。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/speculative/spec_info.py"
s = open(p).read()
if "QFNMX: 非字符串" in s:
    print("already")
    raise SystemExit(0)
old = "        raise ValueError(f\"Unknown speculative algorithm name: {name}\")"
new = ("        if not isinstance(name, str):\n"
       "            # QFNMX: 非字符串（未发布 facts 的惰性兜底）视为关闭投机解码\n"
       "            return cls.NONE\n"
       "        raise ValueError(f\"Unknown speculative algorithm name: {name}\")")
assert old in s
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("from_string defensive patch ok")
