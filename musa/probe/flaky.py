"""同一请求重复 10 次，看输出是否随机（抖动 vs 确定性）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
prompt = prose[:120] + "\n\n人工智能的发展历程可以概括为以下几个阶段："
bad = 0
for i in range(10):
    body = {"model": "default", "prompt": prompt, "max_tokens": 40, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=120).read())
    u, txt = j.get("usage", {}), j["choices"][0]["text"]
    d = sum(c.isdigit() for c in txt) / max(len(txt), 1)
    flag = "崩" if d > 0.5 else "ok"
    bad += d > 0.5
    print(f"#{i + 1} ptok={u.get('prompt_tokens')} 数字比={d:.2f} [{flag}] {txt[:60]!r}", flush=True)
print(f"崩坏 {bad}/10")
