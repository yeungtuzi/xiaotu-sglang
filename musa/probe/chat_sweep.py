"""用 chat completions 端点（套模板）测不同长度的连贯性。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/chat/completions"
src = ""
for p in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"):
    src += open(p).read()

for chars in (0, 8000, 30000, 60000):
    body = {
        "model": "default",
        "messages": [{"role": "user",
                      "content": (src[:chars] + "\n\n上面代码是做什么的？用一句中文回答。" if chars
                                  else "用一句中文说明什么是稀疏注意力。")}],
        "max_tokens": 48, "temperature": 0.0,
    }
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=220).read())
        u = j.get("usage", {})
        txt = j["choices"][0]["message"]["content"]
        nb = sum(1 for c in txt if c not in "\n ")
        print(f"chars={chars:6d} ptok={u.get('prompt_tokens'):6d} 非空白={nb:3d} 输出={txt[:110]!r}", flush=True)
    except Exception as ex:
        print(f"chars={chars:6d} FAIL {type(ex).__name__}: {str(ex)[:100]}", flush=True)
