"""验证 PLE 状态是否跨请求污染：连发相同请求，看输出是否退化。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/chat/completions"


def ask(msg, n=32, tag=""):
    body = {"model": "default", "messages": [{"role": "user", "content": msg}],
            "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=200).read())
    txt = j["choices"][0]["message"]["content"]
    nb = sum(1 for c in txt if c not in "\n ")
    print(f"[{tag}] 非空白={nb:3d} 输出={txt[:120]!r}", flush=True)
    return txt


Q = "用一句中文说明什么是稀疏注意力。"
for i in range(3):
    ask(Q, 32, f"相同问题#{i + 1}")
src = open("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py").read()[:30000]
ask(src + "\n\n上面代码做什么？一句话。", 32, "长载荷")
ask(Q, 32, "再问短问题")
