"""对比 completions / chat 两种端点 + 长短载荷。"""
import json
import urllib.request

B = "http://127.0.0.1:31004"


def post(path, body, tag, n=32):
    r = urllib.request.Request(B + path, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=200).read())
        if "choices" in j and j["choices"]:
            c = j["choices"][0]
            txt = c.get("text") or c.get("message", {}).get("content", "")
            u = j.get("usage", {})
            nb = sum(1 for ch in txt if ch not in "\n ")
            print(f"[{tag}] ptok={u.get('prompt_tokens')} 非空={nb:3d} {txt[:110]!r}", flush=True)
    except Exception as ex:
        print(f"[{tag}] FAIL {type(ex).__name__}: {str(ex)[:90]}", flush=True)


Q = "用一句话说明什么是稀疏注意力："
post("/v1/completions", {"model": "default", "prompt": Q, "max_tokens": 32,
                         "temperature": 0.0, "ignore_eos": True}, "completions-短")
post("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": Q}],
                              "max_tokens": 32, "temperature": 0.0}, "chat-短")
src = open("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py").read()[:20000]
post("/v1/completions", {"model": "default", "prompt": src + "\n上面代码做什么？", "max_tokens": 32,
                         "temperature": 0.0, "ignore_eos": True}, "completions-长")
post("/v1/completions", {"model": "default", "prompt": Q, "max_tokens": 32,
                         "temperature": 0.0, "ignore_eos": True}, "completions-短(再)")
