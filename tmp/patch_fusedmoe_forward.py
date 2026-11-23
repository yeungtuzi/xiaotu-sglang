import ast, shutil
p = "/h/sglang-qsa/python/sglang/srt/layers/moe/fused_moe_triton/layer.py"
src = open(p).read()
if "QFNMX_CPU_MOE_DISPATCH" in src:
    print("already"); raise SystemExit
old = """    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
"""
new = """    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        if os.environ.get("QFNMX_CPU_EXPERTS") == "1":  # QFNMX_CPU_MOE_DISPATCH
            from sglang.srt.layers.moe.qfnmx_cpu_moe import cpu_moe_forward

            return cpu_moe_forward(self, hidden_states, topk_output)
"""
assert old in src, "forward anchor missing"
shutil.copy(p, p + ".bak_qfnmx_fwd")
out = src.replace(old, new, 1)
ast.parse(out)
open(p, "w").write(out)
print("patched FusedMoE.forward dispatch")
