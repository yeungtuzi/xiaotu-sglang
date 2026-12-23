"""在 QSA paged attention 入口打印关键张量（一次），用于与 fork 对照。"""
import ast
import re

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
s = open(DST).read()
if "QFNMX_DBG_PAGED" in s:
    print("already")
    raise SystemExit(0)
lines = s.splitlines()
idx = None
for i, l in enumerate(lines):
    if l.strip().startswith("def _forward_paged_attention("):
        # 函数体第一行
        body = i + 1
        while body < len(lines) and not lines[body].strip():
            body += 1
        idx = body
        break
assert idx is not None, "anchor missing"
indent = re.match(r"\s*", lines[idx]).group(0)
block = [
    f"{indent}# QFNMX_DBG_PAGED",
    f"{indent}if not globals().get('_qfnmx_dbg_paged'):",
    f"{indent}    globals()['_qfnmx_dbg_paged'] = True",
    f"{indent}    try:",
    f"{indent}        _pool = self.token_to_kv_pool",
    f"{indent}        _kb = _pool.get_key_buffer(layer.layer_id)",
    f"{indent}        print(",
    f'{indent}            "[QFNMX_DBG_PAGED] "',
    f'{indent}            f"q={{tuple(q.shape)}} kbuf={{tuple(_kb.shape)}} "',
    f'{indent}            f"topk={{tuple(topk_indices.shape)}} "',
    f'{indent}            f"topk_min={{int(topk_indices.min())}} topk_max={{int(topk_indices.max())}} "',
    f'{indent}            f"topk_neg={{int((topk_indices < 0).sum())}} "',
    f'{indent}            f"ratio={{getattr(_pool, \'qsa_compress_ratio\', None)}} "',
    f'{indent}            f"cpage={{getattr(_pool, \'qsa_compressed_page_size\', None)}} "',
    f'{indent}            f"nslots={{getattr(_pool, \'qsa_token_topk\', None)}}",',
    f"{indent}            flush=True,",
    f"{indent}        )",
    f"{indent}    except Exception as e:",
    f'{indent}        print(f"[QFNMX_DBG_PAGED] failed: {{e}}", flush=True)',
]
lines[idx:idx] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("paged attn probe inserted at line", idx + 1)
