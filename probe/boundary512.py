"""验证 512 token 边界：<512 应正常，>512 应崩。"""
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
TAIL = "\n\n常识问答：中国的首都是"
# 用 chars 控制 token 数，目标 ~300 / ~480 / ~510 / ~600 / ~900
for chars in (700, 1000, 1100, 1300, 1900):
    body = {"model": "default", "prompt": code[:chars] + TAIL, "max_tokens": 8, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=120).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        print(f"ptok={u.get('prompt_tokens'):5d} 答对={'北京' in txt} {txt[:40]!r}", flush=True)
    except Exception as ex:
        print(f"chars={chars} FAIL {type(ex).__name__}", flush=True)
