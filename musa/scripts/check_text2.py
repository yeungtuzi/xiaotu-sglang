import json, urllib.request
text = json.loads(open("/home/mccuseradmin/s5000/qfn15k.jsonl").readline()).get("text", "")[:6000]
def gen(n, ignore_eos, temp):
    req = {"text": text, "sampling_params": {"max_new_tokens": n, "ignore_eos": ignore_eos,
                                             "temperature": temp, "top_p": 0.9 if temp else 1.0}}
    r = urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:31000/generate", data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"}), timeout=900)
    return json.loads(r.read())["text"]
def rep(out, n=80):
    seen = {}
    for i in range(0, max(1, len(out) - n)):
        s = out[i:i+n]
        seen[s] = seen.get(s, 0) + 1
    return max(seen.values()) if seen else 0
for tag, (n, ign, tp) in {"自然结束(512,贪心)": (512, False, 0.0),
                          "强制1024(贪心)": (1024, True, 0.0)}.items():
    o = gen(n, ign, tp)
    print(f"[{tag}] len={len(o)} 最长重复(80字)={rep(o)} 尾部: {o[-160:]!r}", flush=True)
