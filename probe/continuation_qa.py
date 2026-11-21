"""无歧义续写判据：filler + '中国的首都是' → 期望 '北京'。"""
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

TAIL = "\n\n常识问答：中国的首都是"
for c in (0, 4000, 16000, 48000, 59000):
    body = {"model": "default", "prompt": src[:c] + TAIL, "max_tokens": 16, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=240).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        ok = "北京" in txt
        print(f"填充{c:6d} ptok={u.get('prompt_tokens'):6d} 答对={ok} {txt[:60]!r}", flush=True)
    except Exception as ex:
        print(f"填充{c:6d} FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
