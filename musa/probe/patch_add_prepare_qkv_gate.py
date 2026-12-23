"""把 fork 的 _prepare_qkv_gate 调度器加到 0.5.16 的 Qwen3_5AttentionDecoderLayer（纯新增方法）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
s = open(p).read()
if "_prepare_qkv_gate" in s:
    print("already")
    raise SystemExit(0)
method = '''    def _prepare_qkv_gate(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """QFNMX: 从 fork 回移的 q/k/v/gate 准备调度器（MUSA 走 native 分支）。"""
        if _is_cuda and self.attn_output_gate:
            return self.forward_prepare_cuda_fused(
                positions=positions,
                hidden_states=hidden_states,
            )
        if (_is_hip or _is_xpu or _is_cpu) and self.attn_output_gate:
            return self.forward_prepare_fused_gate(
                positions=positions,
                hidden_states=hidden_states,
            )
        if (
            _is_npu
            and self.attn_output_gate
            and forward_batch is not None
            and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        ):
            return self.forward_prepare_npu_prefill(positions, hidden_states)
        if not _is_npu or not self.attn_output_gate:
            return self.forward_prepare_native(
                positions=positions,
                hidden_states=hidden_states,
            )
        return self.forward_prepare_npu(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

'''
anchor = "    def self_attention(\n"
i = s.index(anchor)
s = s[:i] + method + s[i:]
open(p, "w").write(s)
ast.parse(s)
print("_prepare_qkv_gate added")
