"""长上下文语义测试：真实填充 + 自然提问 + 不强制 EOS。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
src = ""
for p in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/qsa_kv_pool.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/model_runner.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/managers/scheduler.py"):
    try:
        src += open(p).read()
    except OSError:
        pass

# 关键：不用 ignore_eos，给足 token，问题是自然语言
Q = "\n\n上面是一些 Python 代码。现在请回答：中国的首都是哪座城市？"
for c in (0, 4000, 16000, 48000):
    filler = src[:c]
    body = {"model": "default", "prompt": filler + Q, "max_tokens": 24, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=220).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        print(f"填充{c:6d}字符 ptok={u.get('prompt_tokens'):6d} {txt[:80]!r}", flush=True)
    except Exception as ex:
        print(f"填充{c:6d} FAIL {type(ex).__name__}: {str(ex)[:80]}", flush=True)
