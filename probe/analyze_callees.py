"""列出指定算子内部的子调用（谁在消耗 CPU）。"""
import sys
import pstats

path = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/probe/dec.prof"
st = pstats.Stats(path)

TARGETS = ["outplace_fused_experts", "inplace_all_reduce", "deep_gemm_fp8_fp8_bf16_nt", "musa_per_token_group_quant_8bit"]

keymap = {}
for key, val in st.stats.items():
    keymap[id(key)] = (key, val)

for key, val in st.stats.items():
    name = key.name if hasattr(key, "name") else (key[2] if isinstance(key, tuple) and len(key) > 2 else str(key))
    if name not in TARGETS:
        continue
    cc, nc, tt, ct, callers = val[0], val[1], val[2], val[3], val[4]
    fname = key.filename if hasattr(key, "filename") else (key[0] if isinstance(key, tuple) else "?")
    print(f"\n### {name}  n={nc} self={tt*1e3:.1f}ms cum={ct*1e3:.1f}ms  ({fname.split('/')[-1]})")
    # callees: scan all entries whose callers include our key
    kids = []
    for k2, v2 in st.stats.items():
        callers2 = v2[4]
        for ck, cv in callers2.items():
            same = (ck is key) or (ck == key)
            if not same and hasattr(ck, "name") and hasattr(key, "name"):
                same = ck.name == key.name and ck.lineno == key.lineno
            if same:
                n2 = k2.name if hasattr(k2, "name") else str(k2)
                f2 = k2.filename if hasattr(k2, "filename") else "?"
                kids.append((v2[2] * 1e3, cv[1], n2, f2))
    for tt2, nc2, n2, f2 in sorted(kids, key=lambda r: -r[0])[:8]:
        print(f"    self={tt2:8.2f}ms x{nc2:<5d} {n2[:38]:40s} {f2.split('/')[-1][:26]}")
