"""PLE offload: 用已验证的 host_embedding_gather 替代 MUSA 上会非法访存的内核。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_HOST_GATHER" in s:
    print("already")
    raise SystemExit(0)

old = """        if _ple_skip_in_capture():
            return output
        if flat_ids.numel():
            table, ids = self.weight, flat_ids"""
new = """        if _ple_skip_in_capture():
            return output
        # QFNMX_PLE_HOST_GATHER: 表在 pinned 主机内存时，用 UVA gather（MUSA 上原内核非法访存）
        if (
            flat_ids.numel()
            and self.weight.device.type == "cpu"
            and self._segments is None
            and __import__("os").environ.get("QFNMX_PLE_HOST_GATHER", "1") == "1"
        ):
            from sglang.srt.layers.quantization.host_gather import (
                host_embedding_gather,
            )

            _vs = self.shard_indices.org_vocab_start_index
            _ve = self.shard_indices.org_vocab_end_index
            _ok = (flat_ids >= _vs) & (flat_ids < _ve)
            _local = (flat_ids - _vs).clamp_(0, self.weight.shape[0] - 1)
            _sc = getattr(self, "row_scales", None)
            if _sc is not None and _sc.device.type != "cpu":
                _sc = None
            _emb = host_embedding_gather(self.weight, _local, _sc)
            _emb = torch.where(_ok.unsqueeze(-1), _emb, torch.zeros_like(_emb))
            output.copy_(_emb.view(expected_shape))
            return output
        if flat_ids.numel():
            table, ids = self.weight, flat_ids"""
assert old in s, "gather anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(open(P).read())
print("ple host gather installed")
