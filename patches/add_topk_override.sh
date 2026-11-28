#!/bin/bash
# J386：给 launch_pf1.sh 加一个可选 TOPK 覆盖（不传则完全不变），用于 index_topk 的对照实验。
F=/h/launch_pf1.sh
cp -a "$F" "${F}.bak_j386"
if grep -q 'J386' "$F"; then echo "already patched"; exit 0; fi
python3.10 - "$F" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
anchor = "export LOG=/h/probe/ds41f_${TAG}.log"
assert s.count(anchor) == 1
add = ('# J386：可选 index_topk 覆盖（实验用；不传 TOPK 时行为不变）\n'
       'if [ -n "${TOPK:-}" ]; then\n'
       '  export EXTRA_OVERRIDE="${EXTRA_OVERRIDE} --json-model-override-args {\\"index_topk\\":${TOPK}}"\n'
       'fi\n')
s = s.replace(anchor, add + anchor)
open(p, "w").write(s)
print("patched")
PY
grep -n "J386" -A3 "$F" | head -6
