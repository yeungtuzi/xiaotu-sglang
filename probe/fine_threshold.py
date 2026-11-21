"""细扫：同一目标提示 + 不同长度填充，找出 prefill 崩坏的确切 token 阈值。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
TARGET = "\n\n人工智能的发展历程可以概括为以下几个阶段："
for filler_chars in (40, 55, 70, 85, 100, 115, 130):
    body = {"model": "default", "prompt": prose[:filler_chars] + TARGET,
            "max_tokens": 60, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=150).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        d = sum(c.isdigit() for c in txt) / max(len(txt), 1)
        print(f"填充{filler_chars:4d} ptok={u.get('prompt_tokens'):4d} 数字比={d:.2f} {txt[:75]!r}", flush=True)
    except Exception as ex:
        print(f"填充{filler_chars} FAIL {type(ex).__name__}", flush=True)
