"""小/中载荷连贯性检查。"""
import json
import time
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
src = open("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py").read()[:30000]
cases = [
    ("短问答", "用一句话说明什么是稀疏注意力：", 64),
    ("中载荷总结", src + "\n这段代码做什么？", 64),
]
for tag, q, n in cases:
    body = {"model": "default", "prompt": q, "max_tokens": n,
            "temperature": 0.0, "ignore_eos": True}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    j = json.loads(urllib.request.urlopen(r, timeout=150).read())
    dt = time.time() - t0
    u = j.get("usage", {})
    txt = j["choices"][0]["text"]
    print(f"[{tag}] {dt:.1f}s ptok={u.get('prompt_tokens')} gtok={u.get('completion_tokens')}")
    print("  输出:", repr(txt[:180]), flush=True)
