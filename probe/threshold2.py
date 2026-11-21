"""细化阈值：代码填充 vs 中文散文填充。"""
import glob
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
code = ""
for p in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/qsa_kv_pool.py"):
    try:
        code += open(p).read()
    except OSError:
        pass
prose = ""
for p in sorted(glob.glob("/home/mccuseradmin/s5000/probe/../sgl-musa-0516/dev-docs/*.md"))[:3]:
    try:
        prose += open(p, errors="ignore").read()
    except OSError:
        pass
print(f"code={len(code)} prose={len(prose)}", flush=True)
TAIL = "\n\n常识问答：中国的首都是"

for tag, base in (("代码", code), ("散文", prose)):
    for chars in (1000, 2000, 4000, 8000):
        if len(base) < chars:
            continue
        body = {"model": "default", "prompt": base[:chars] + TAIL, "max_tokens": 8,
                "temperature": 0.0}
        r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            j = json.loads(urllib.request.urlopen(r, timeout=120).read())
            u, txt = j.get("usage", {}), j["choices"][0]["text"]
            print(f"[{tag}] chars={chars:5d} ptok={u.get('prompt_tokens'):5d} "
                  f"答对={'北京' in txt} {txt[:40]!r}", flush=True)
        except Exception as ex:
            print(f"[{tag}] chars={chars} FAIL {type(ex).__name__}", flush=True)
