"""一次性打印量化配置的 ignored/exclude 与 shared expert 的实际量化方法。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/w4afp8.py"
s = open(p).read()
if "QFNMX_DEBUG_CFG" in s:
    print("already")
    raise SystemExit(0)
old = """        if isinstance(layer, LinearBase):
            if is_layer_skipped(prefix, self.ignored_layers):
                return UnquantizedLinearMethod()
            return Fp8LinearMethod(self)"""
new = """        if isinstance(layer, LinearBase):
            _skip = is_layer_skipped(prefix, self.ignored_layers)
            if "shared_expert" in prefix and not getattr(
                self, "_qfnmx_logged", False
            ):
                self._qfnmx_logged = True
                print(
                    f"[QFNMX_DEBUG_CFG] ignored_layers={self.ignored_layers[:6]} "
                    f"prefix={prefix} skip={_skip}",
                    flush=True,
                )
            if _skip:
                return UnquantizedLinearMethod()
            return Fp8LinearMethod(self)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("debug print added")
