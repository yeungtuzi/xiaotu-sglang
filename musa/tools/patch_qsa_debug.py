"""在 QSA extend metadata 的 repeat_interleave 前打印关键字段（标记 QSA_META_DBG）。"""
import ast, shutil, sys

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
anchor = """                token_to_batch_idx = torch.repeat_interleave(
                    torch.arange(
                        batch_size,"""
dbg = """                import sys as _sys
                print("[QSA_META_DBG] mode=%s bs=%s n_pos=%s extend=%s dtype=%s dev=%s lens=%s prefix=%s" % (
                        forward_batch.forward_mode, batch_size, num_position_tokens,
                        (extend_seq_lens.tolist() if hasattr(extend_seq_lens, "tolist") else extend_seq_lens),
                        extend_seq_lens.dtype, extend_seq_lens.device,
                        (sequence_lengths.tolist() if hasattr(sequence_lengths, "tolist") else sequence_lengths),
                        (forward_batch.extend_prefix_lens.tolist()
                         if getattr(forward_batch, "extend_prefix_lens", None) is not None
                         and hasattr(forward_batch.extend_prefix_lens, "tolist")
                         else getattr(forward_batch, "extend_prefix_lens", None))),
                      file=_sys.stderr, flush=True)
"""
src = open(p).read()
if "QSA_META_DBG" in src:
    print("already patched")
    sys.exit(0)
if anchor not in src:
    print("anchor not found")
    sys.exit(1)
shutil.copy(p, p + ".bak_qfnm_meta")
open(p, "w").write(src.replace(anchor, dbg + anchor, 1))
ast.parse(open(p).read())
print("meta debug added")
