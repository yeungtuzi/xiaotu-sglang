"""MIXED_PRECISION 走 modelopt_mixed（按 quantized_layers 逐层量化），可用环境变量回退。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/configs/model_config.py"
s = open(p).read()
if "QFNMX_USE_MIXED" in s:
    print("already")
    raise SystemExit(0)
old = """            return {"quant_method": "w4afp8", "quant_algo": quant_algo}"""
new = """            # QFNMX_USE_MIXED: ModelOpt MIXED_PRECISION 是逐层量化，
            # 必须按 quantized_layers 判定；非列表层保持 bf16
            import os as _os

            if _os.environ.get("QFNMX_QUANT_CFG", "mixed") == "mixed":
                return {
                    "quant_method": "modelopt_mixed",
                    "quant_algo": quant_algo,
                    "quantized_layers": quantized_layers,
                    "ignore": json_quant_configs.get("ignore"),
                }
            return {"quant_method": "w4afp8", "quant_algo": quant_algo}"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("modelopt_mixed wired")
