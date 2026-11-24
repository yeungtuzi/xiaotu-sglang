import ast, shutil
p = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
src = open(p).read()
if "QFNMX_NO_FLASHMLA" in src:
    print("already"); raise SystemExit
old = """def _create_flashmla_metadata():"""
new = """def _create_flashmla_metadata():
    if os.environ.get("QFNMX_NO_FLASHMLA") == "1":  # QFNMX_NO_FLASHMLA
        import types

        return types.SimpleNamespace(tile_scheduler_metadata=None, num_splits=None)
"""
assert old in src
shutil.copy(p, p + ".bak_qfnmx_nofmla")
out = src.replace(old, new, 1)
ast.parse(out)
open(p, "w").write(out)
print("patched _create_flashmla_metadata")
