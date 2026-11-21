"""在 SGLang 的 all_gather_single 调用点加日志（env QFNMX_AGDBG=1 时生效）。"""
import ast, os
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/distributed/parallel_state.py"
s = open(F).read()
if "QFNMX_AGDBG" in s:
    print("already"); raise SystemExit
old = "            all_gather_single(output, input, group=self.device_group)"
new = """            if os.environ.get("QFNMX_AGDBG") == "1":
                print(f"[AGDBG] out shape={tuple(output.shape)} contig={output.is_contiguous()} "
                      f"numel={output.numel()} in shape={tuple(input.shape)} contig={input.is_contiguous()} "
                      f"numel={input.numel()} dtype={input.dtype} ws={torch.distributed.get_world_size(self.device_group)} "
                      f"capture={os.environ.get('MUSA_ARENA_CAPTURE')}", flush=True)
            all_gather_single(output, input, group=self.device_group)"""
assert s.count(old) == 1, s.count(old)
open(F, "w").write(s.replace(old, new, 1))
ast.parse(open(F).read())
print("patched ag debug")
