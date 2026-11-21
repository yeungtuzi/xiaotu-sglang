"""QSATokenToKVPool 不接受 use_mla，按条件传入。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(p).read()
if "QSA_POOL_KWARGS" in s:
    print("already")
    raise SystemExit(0)
old = "            use_mla=self.use_mla_backend,\n            start_layer=self.layer_info.start_layer,"
new = ("            # QSA_POOL_KWARGS: QSA pool 没有 use_mla 参数\n"
       "            **({} if _qsa_profile is not None else {\"use_mla\": self.use_mla_backend}),\n"
       "            start_layer=self.layer_info.start_layer,")
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("qsa pool kwargs fixed")
