"""反复尝试 import 目标模块，把缺失的符号从 fork 自动补进 DST（最多 N 轮）。"""
import os
import re
import shutil
import subprocess
import sys

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
PY = "/root/.virtualenvs/sglang-default/bin/python"
TARGET = sys.argv[1] if len(sys.argv) > 1 else "sglang.srt.layers.quantization.mxfp4"
MAX = int(sys.argv[2]) if len(sys.argv) > 2 else 40


def extract(text, sym):
    m = re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b|^{re.escape(sym)}\s*=", text, re.M)
    if not m:
        return None
    rest = text[m.start():]
    m2 = re.search(r"^(?:async\s+def|def|class)\s+\w+|^[A-Z_][A-Z0-9_]*\s*=|^@\w+", rest[1:], re.M)
    end = len(rest) if not m2 else 1 + m2.start()
    return rest[:end].rstrip() + "\n"


def append_symbol(dst_file, sym, block):
    txt = open(dst_file).read()
    if re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b|^{re.escape(sym)}\s*=", txt, re.M):
        return False
    open(dst_file, "w").write(txt.rstrip() + "\n\n\n" + block)
    return True


done = []
for it in range(MAX):
    r = subprocess.run(
        [PY, "-c", f"import {TARGET}; print('IMPORT_OK')"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": DST.replace("/sglang", "")},
    )
    out = r.stdout + r.stderr
    if "IMPORT_OK" in out:
        print("IMPORT_OK")
        break
    mm = re.search(r"No module named '([\w\.]+)'", out)
    if mm:
        mod = mm.group(1)
        rel = mod.replace("sglang.", "").replace(".", "/")
        srcs = [os.path.join(SRC, rel + ".py"), os.path.join(SRC, rel, "__init__.py")]
        src = next((p for p in srcs if os.path.isfile(p)), None)
        if src is None:
            print("STOP: fork also lacks module", mod)
            break
        dstp = src.replace(SRC, DST)
        os.makedirs(os.path.dirname(dstp), exist_ok=True)
        shutil.copyfile(src, dstp)
        done.append((mod, rel, True))
        print(f"[{it+1}] copied module {mod}")
        continue

    m = re.search(r"cannot import name '(\w+)' from '([\w\.]+)'", out)
    if not m:
        print("STOP: unrecognized error")
        print("\n".join(out.strip().splitlines()[-12:]))
        break
    sym, mod = m.group(1), m.group(2)
    rel = mod.replace("sglang.", "").replace(".", "/")
    src_candidates = [os.path.join(SRC, rel + ".py"), os.path.join(SRC, rel, "__init__.py")]
    src_file = next((p for p in src_candidates if os.path.isfile(p)), None)
    block = extract(open(src_file).read(), sym) if src_file else None
    if block is None:
        g = subprocess.run(["grep", "-rln", f"def {sym}(", SRC], capture_output=True, text=True)
        cands = [x for x in (g.stdout or "").splitlines() if x.endswith(".py")]
        if cands:
            src_file = cands[0]
            block = extract(open(src_file).read(), sym)
            rel = os.path.relpath(src_file, SRC)[:-3]
    if block is None:
        print(f"STOP: cannot locate symbol {sym} (from {mod})")
        break
    dst_file = os.path.join(DST, rel + ".py")
    if not os.path.exists(dst_file):
        dst_file = os.path.join(DST, rel, "__init__.py")
    if not os.path.exists(dst_file):
        print(f"STOP: dst file missing for {mod}")
        break
    ok = append_symbol(dst_file, sym, block)
    done.append((sym, rel, ok))
    print(f"[{it+1}] {sym} -> {rel} ({'added' if ok else 'already'})")

print("DONE", len(done), "symbols")
