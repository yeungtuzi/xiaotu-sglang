"""把 checkpoint 的 ignore 列表接到 W4AFp8Config.ignored_layers（本应 bf16 的层不再被 FP8 量化）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/w4afp8.py"
s = open(p).read()
if "QFNMX_IGNORE" in s:
    print("already")
    raise SystemExit(0)
old = """        weight_block_size = [128, 128]
        return cls(
            is_checkpoint_fp8_serialized=is_checkpoint_fp8_serialized,
            is_checkpoint_w4afp8_serialized=is_checkpoint_w4afp8_serialized,
            linear_activation_scheme=linear_activation_scheme,
            moe_activation_scheme=moe_activation_scheme,
            weight_block_size=weight_block_size,
        )"""
new = """        weight_block_size = [128, 128]
        # QFNMX_IGNORE: ModelOpt 的 ignore 列表（embed / shared_expert / hyper_connection /
        # ple 等）是"保持 bf16"的层，必须透传给 ignored_layers
        _ignored = (
            config.get("ignore")
            or config.get("ignored_layers")
            or config.get("exclude_modules")
            or []
        )
        return cls(
            is_checkpoint_fp8_serialized=is_checkpoint_fp8_serialized,
            is_checkpoint_w4afp8_serialized=is_checkpoint_w4afp8_serialized,
            linear_activation_scheme=linear_activation_scheme,
            moe_activation_scheme=moe_activation_scheme,
            weight_block_size=weight_block_size,
            ignored_layers=list(_ignored),
        )"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("ignore list wired")
