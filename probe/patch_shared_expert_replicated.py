"""TP 分片后 shared expert 中间维不能被 FP8 block(128) 整除时，改为复制式计算，
并且只对路由部分做 all-reduce（保持数值等价）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
s = open(p).read()
if "_shared_expert_replicated" in s:
    print("already")
    raise SystemExit(0)

# A) 在 __init__ 里决策是否复制式
a_old = """        if (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        ):
            self.shared_expert = Qwen2MoeMLP("""
a_new = """        # QFNMX: shared expert 若按 TP 分片后中间维不能被 FP8 block(128) 整除，
        # 则该分片无法使用 block-quant 权重尺度 -> 改为复制式计算（全量 640）。
        _tp = get_parallel().tp_size
        _sei = int(config.shared_expert_intermediate_size or 0)
        self._shared_expert_replicated = bool(
            _sei > 0
            and _tp > 1
            and _sei % 128 == 0
            and (_sei // _tp) % 128 != 0
        )
        if self._shared_expert_replicated:
            print(
                f"[QFNMX] shared expert 复制式（sei={_sei}, tp={_tp} 分片不整除 128）",
                flush=True,
            )
        if (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        ):
            self.shared_expert = Qwen2MoeMLP("""
assert a_old in s, "A anchor"
s = s.replace(a_old, a_new, 1)

# B) 复制式时用 tp_rank=0/tp_size=1
b_old = """                    dict(tp_rank=0, tp_size=1)
                    if (
                        get_moe_a2a_backend().is_deepep()
                        or get_moe_a2a_backend().is_flashinfer()
                    )"""
b_new = """                    dict(tp_rank=0, tp_size=1)
                    if (
                        getattr(self, "_shared_expert_replicated", False)
                        or get_moe_a2a_backend().is_deepep()
                        or get_moe_a2a_backend().is_flashinfer()
                    )"""
assert b_old in s, "B anchor"
s = s.replace(b_old, b_new, 1)

# C) forward 里初始化标记
c_old = "        if hidden_states.shape[0] == 0:\n            # M=0 guard for idle DP ranks"
c_new = "        _did_replicated_ar = False\n        if hidden_states.shape[0] == 0:\n            # M=0 guard for idle DP ranks"
assert c_old in s, "C anchor"
s = s.replace(c_old, c_new, 1)

# D) 路由分支后，若复制式则先对路由部分做 AR
d_old = """            shared_output = self._forward_shared_experts(
                hidden_states, apply_gate=not use_fused_gate
            )
            final_hidden_states = self._forward_router_experts(hidden_states)"""
d_new = """            shared_output = self._forward_shared_experts(
                hidden_states, apply_gate=not use_fused_gate
            )
            final_hidden_states = self._forward_router_experts(hidden_states)
            if (
                getattr(self, "_shared_expert_replicated", False)
                and self.tp_size > 1
                and not should_skip_post_experts_all_reduce(is_tp_path=True)
                and not get_moe_a2a_backend().is_flashinfer()
            ):
                # QFNMX: 只 reduce 路由部分，共享专家是复制式（各 rank 相同）
                final_hidden_states = tensor_model_parallel_all_reduce(
                    final_hidden_states
                )
                _did_replicated_ar = True"""
assert d_old in s, "D anchor"
s = s.replace(d_old, d_new, 1)

# E) 末尾 AR 条件加上 not _did_replicated_ar
e_old = """            not defer_finalize
            and self.tp_size > 1"""
e_new = """            not defer_finalize
            and not _did_replicated_ar
            and self.tp_size > 1"""
assert e_old in s, "E anchor"
s = s.replace(e_old, e_new, 1)

open(p, "w").write(s)
ast.parse(s)
print("shared expert replicated patch applied")
