"""小长度精扫：找出崩坏的确切 token 阈值。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
BASE = "稀疏注意力只让每个查询看到少数被选中的键值。"
for reps in (1, 2, 4, 8, 16, 32, 64):
    q = BASE * reps + "\n请用一句话说明上面在讲什么："
    body = {"model": "default", "prompt": q, "max_tokens": 24,
            "temperature": 0.0, "ignore_eos": True}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=120).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        nb = sum(1 for c in txt if c not in "\n ")
        print(f"reps={reps:3d} ptok={u.get('prompt_tokens'):4d} 非空={nb:3d} {txt[:100]!r}", flush=True)
    except Exception as ex:
        print(f"reps={reps:3d} FAIL {type(ex).__name__}: {str(ex)[:80]}", flush=True)
