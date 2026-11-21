"""发一个请求，并立刻把同一次请求的 moe_x 与 fem_*_1 复制到固定文件名。"""
import glob
import json
import os
import shutil
import time
import urllib.request

P = "/home/mccuseradmin/s5000/probe"
body = {
    "model": "qfn",
    "prompt": "import os\n\ndef read_file(p):\n    \"\"\"Read and return\"\"\"\n",
    "max_tokens": 2,
    "temperature": 0.0,
}
req = urllib.request.Request(
    "http://127.0.0.1:31004/v1/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=120) as r:
    out = json.loads(r.read())
print("请求成功:", out["choices"][0]["text"][:40])

for p in ("pair_x.pt", "pair_mid.pt"):
    fp = os.path.join(P, p)
    if os.path.exists(fp):
        os.remove(fp)

found_x = found_m = None
for _ in range(40):
    xs = sorted(glob.glob(f"{P}/moe_x_*.pt"), key=os.path.getmtime)
    ms = sorted(glob.glob(f"{P}/fem_*_1.pt"), key=os.path.getmtime)
    if xs and ms:
        found_x, found_m = xs[-1], ms[-1]
        break
    time.sleep(0.25)
if not (found_x and found_m):
    print("✗ 没找到 dump:", found_x, found_m)
    raise SystemExit(1)
shutil.copy(found_x, os.path.join(P, "pair_x.pt"))
shutil.copy(found_m, os.path.join(P, "pair_mid.pt"))
print("已复制:", os.path.basename(found_x), os.path.basename(found_m))
