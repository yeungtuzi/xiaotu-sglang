"""用中文散文填充测长上下文。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
print(f"散文 {len(prose)} 字符", flush=True)
TAIL = "\n\n常识问答：中国的首都是"
for chars in (300, 500, 800, 1100, 1400):
    if len(prose) < chars:
        continue
    body = {"model": "default", "prompt": prose[:chars] + TAIL, "max_tokens": 8, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=240).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        print(f"chars={chars:6d} ptok={u.get('prompt_tokens'):6d} 答对={'北京' in txt} {txt[:40]!r}", flush=True)
    except Exception as ex:
        print(f"chars={chars} FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
