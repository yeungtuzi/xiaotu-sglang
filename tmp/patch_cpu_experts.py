import ast, shutil
p = "/h/sglang-qsa/python/sglang/srt/layers/moe/fused_moe_triton/layer.py"
src = open(p).read()
if "QFNMX_CPU_EXPERTS" in src:
    print("already"); raise SystemExit
old = "        self.quant_method.create_weights("
new = """        if os.environ.get("QFNMX_CPU_EXPERTS") == "1":  # QFNMX_CPU_EXPERTS
            with torch.device("cpu"):
                self.quant_method.create_weights("""
i = src.index(old)
# 找到该调用的结束（匹配括号）
j = i + len(old)
depth = 1
while depth:
    ch = src[j]
    if ch == "(":
        depth += 1
    elif ch == ")":
        depth -= 1
    j += 1
call = src[i:j]
body = call[len(old):]
indented = "\n".join(("    " + l if l.strip() else l) for l in body.split("\n"))
replacement = new + indented + "\n        else:\n            self.quant_method.create_weights(" + body
out = src[:i] + replacement + src[j:]
if "import os" not in out.split("\n\n")[0]:
    out = "import os\n" + out
ast.parse(out)
shutil.copy(p, p + ".bak_qfnmx_cpu")
open(p, "w").write(out)
print("patched FusedMoE create_weights for CPU experts")
