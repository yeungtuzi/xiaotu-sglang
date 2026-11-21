"""打印 QSATokenToKVPool 的关键容量/压缩缓冲信息（一次）。"""
import ast

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/qsa_kv_pool.py"
src = open(DST).read()
if "QFNMX_DBG_POOL" in src:
    print("already")
    raise SystemExit(0)
tree = ast.parse(src)
target = None
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == "QSATokenToKVPool":
        for f in node.body:
            if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                target = f
                break
assert target is not None, "init not found"
lines = src.splitlines()
end = target.end_lineno  # 1-based, last line of __init__
indent = " " * (target.col_offset + 4)
block = [
    f"{indent}# QFNMX_DBG_POOL",
    f"{indent}if not globals().get('_qfnmx_dbg_pool'):",
    f"{indent}    globals()['_qfnmx_dbg_pool'] = True",
    f"{indent}    try:",
    f"{indent}        _cp = self.qsa_compressed_k_buffer_pool",
    f"{indent}        _shapes = [tuple(t.shape) for t in _cp][:3]",
    f"{indent}        _info = dict(",
    f"{indent}            cls=type(self).__name__,",
    f"{indent}            size=getattr(self, 'size', None),",
    f"{indent}            page=getattr(self, 'page_size', None),",
    f"{indent}            cpage=getattr(self, 'qsa_compressed_page_size', None),",
    f"{indent}            ratio=getattr(self, 'qsa_compress_ratio', None),",
    f"{indent}            topk=getattr(self, 'qsa_token_topk', None),",
    f"{indent}            slots=getattr(self, 'num_request_slots', None),",
    f"{indent}            idx_dtype=str(getattr(self, 'qsa_indexer_dtype', None)),",
    f"{indent}            cbuf_shapes=_shapes,",
    f"{indent}            n_cbuf=len(_cp),",
    f"{indent}        )",
    f'{indent}        print(f"[QFNMX_DBG_POOL] {{_info}}", flush=True)',
    f"{indent}    except Exception as e:",
    f'{indent}        print(f"[QFNMX_DBG_POOL] failed: {{e}}", flush=True)',
]
lines[end:end] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("pool debug inserted after line", end)
