"""0.5.16 计算路径不实现 fork 的 defer-finalize 融合：
1) boundary 决策恒为不 defer；2) MoE forward 接受该参数（True 时才跳过内部 AR）。"""
import ast

# 1) exit.py: 强制不 defer
p1 = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/exit.py"
s1 = open(p1).read()
if "QFNMX no defer" not in s1:
    old = """        defer_moe_finalize = (
            self.plan.fusions is not None
            and self.plan.fusions.can_defer_finalize(self.plan, forward_batch)
        )"""
    new = """        # QFNMX no defer: 0.5.16 没有 fork 的融合 consumer kernel，
        # 因此恒不推迟 finalize（MoE 块自己做 all-reduce，保持原生计算路径）
        defer_moe_finalize = False"""
    assert old in s1, "exit anchor missing"
    s1 = s1.replace(old, new, 1)
    open(p1, "w").write(s1)
    ast.parse(s1)
    print("exit.py forced no-defer")

# 2) qwen2_moe.py: 接受 defer_finalize
p2 = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
s2 = open(p2).read()
if "defer_finalize" in s2:
    print("qwen2_moe already")
    raise SystemExit(0)
old_sig = """        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if get_moe_a2a_backend().is_deepep():"""
new_sig = """        forward_batch: Optional[ForwardBatch] = None,
        defer_finalize: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if get_moe_a2a_backend().is_deepep():"""
assert old_sig in s2, "moe sig anchor missing"
s2 = s2.replace(old_sig, new_sig, 1)

old_ar = """        if (
            self.tp_size > 1
            and not should_skip_post_experts_all_reduce(
                is_tp_path=True,
            )
            and not get_moe_a2a_backend().is_flashinfer()
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)"""
new_ar = """        if (
            not defer_finalize
            and self.tp_size > 1
            and not should_skip_post_experts_all_reduce(
                is_tp_path=True,
            )
            and not get_moe_a2a_backend().is_flashinfer()
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)"""
assert old_ar in s2, "moe ar anchor missing"
s2 = s2.replace(old_ar, new_ar, 1)
open(p2, "w").write(s2)
ast.parse(s2)
print("qwen2_moe defer_finalize accepted")
