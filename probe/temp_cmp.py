"""同一 prompt：贪心 vs 采样 vs top_p，判断是前向还是 argmax 的问题。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
for fc in (70, 85):
    prompt = prose[:fc] + "\n\n人工智能的发展历程可以概括为以下几个阶段："
    for tag, extra in (("贪心", {"temperature": 0.0}),
                       ("采样0.7", {"temperature": 0.7, "top_p": 0.9}),
                       ("采样0.9", {"temperature": 0.9, "top_p": 0.95})):
        body = {"model": "default", "prompt": prompt, "max_tokens": 40}
        body.update(extra)
        r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        j = json.loads(urllib.request.urlopen(r, timeout=120).read())
        txt = j["choices"][0]["text"]
        d = sum(c.isdigit() for c in txt) / max(len(txt), 1)
        print(f"fill={fc} [{tag}] 数字比={d:.2f} {txt[:70]!r}", flush=True)
