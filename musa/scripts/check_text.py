import json, urllib.request, re
PROMPT = open("/home/mccuseradmin/s5000/qfn15k.jsonl").readline()
try:
    d = json.loads(PROMPT)
    text = d.get("text") or d.get("prompt") or str(d)
except Exception:
    text = PROMPT[:3000]
req = {
    "text": text[:6000],
    "sampling_params": {"max_new_tokens": 1024, "min_new_tokens": 1024, "ignore_eos": True,
                        "temperature": 0.7, "top_p": 0.9},
}
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:31000/generate", data=json.dumps(req).encode(),
    headers={"Content-Type": "application/json"}), timeout=600)
out = json.loads(r.read())["text"]
print(f"len={len(out)} 尾部是否重复：")
tail = out[-600:]
print("---- 尾 600 字 ----")
print(tail)
# 简易重复度：最长重复子串占比
best = 0
for n in (40, 80, 150):
    seen = {}
    for i in range(0, len(out) - n):
        s = out[i:i+n]
        seen[s] = seen.get(s, 0) + 1
    rep = max(seen.values()) if seen else 0
    print(f"长度 {n} 的片段最大重复次数: {rep}")
    best = max(best, rep)
print("REPETITION_OK" if best <= 3 else "REPETITION_SUSPECT")
