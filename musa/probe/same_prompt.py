"""同一目标提示，前面加/不加填充：唯一变量是上下文长度。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
TARGET = "\n\n人工智能的发展历程可以概括为以下几个阶段："
for filler_chars in (0, 600, 2000, 6000):
    body = {"model": "default", "prompt": prose[:filler_chars] + TARGET,
            "max_tokens": 80, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=200).read())
    u, txt = j.get("usage", {}), j["choices"][0]["text"]
    digits = sum(c.isdigit() for c in txt)
    print(f"填充{filler_chars:5d}字符 ptok={u.get('prompt_tokens'):5d} "
          f"数字占比={digits / max(len(txt), 1):.2f} {txt[:110]!r}", flush=True)
