"""定位长上下文崩坏阈值：不同 prompt 长度下的输出内容。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
src = ""
for p in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"):
    src += open(p).read()

for chars in (2000, 8000, 20000, 40000, 60000):
    q = src[:chars] + "\n\n请用一句话说明上面代码的作用："
    body = {"model": "default", "prompt": q, "max_tokens": 24,
            "temperature": 0.0, "ignore_eos": True}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=200).read())
        u = j.get("usage", {})
        txt = j["choices"][0]["text"]
        nonblank = sum(1 for c in txt if c not in "\n ")
        print(f"chars={chars:6d} ptok={u.get('prompt_tokens'):6d} "
              f"非空白字符={nonblank:3d} 输出={txt[:90]!r}", flush=True)
    except Exception as ex:
        print(f"chars={chars:6d} FAIL {type(ex).__name__}: {str(ex)[:110]}", flush=True)
