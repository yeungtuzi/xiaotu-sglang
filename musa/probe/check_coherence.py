"""连贯性检查 + decode 与上下文长度的关系。"""
import glob
import json
import time
import urllib.request

PORT = 31004
URL = f"http://127.0.0.1:{PORT}/v1/completions"


def req(prompt, n, tag):
    body = {"model": "default", "prompt": prompt, "max_tokens": n, "temperature": 0.0,
            "ignore_eos": True, "stream": False}
    data = json.dumps(body).encode()
    r = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=300) as resp:
        j = json.loads(resp.read())
    dt = time.time() - t0
    txt = j["choices"][0]["text"]
    usage = j.get("usage", {})
    print(f"[{tag}] {dt:.2f}s  prompt_tok={usage.get('prompt_tokens')} "
          f"gen_tok={usage.get('completion_tokens')}  {usage.get('completion_tokens',0)/dt:.2f} tok/s")
    return txt, dt, usage


# 真实源码载荷
src = ""
for p in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py",
          "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"):
    src += open(p).read()
print(f"载荷字符数={len(src)}", flush=True)

# 1) 长上下文 + 总结（连贯性）
q = "下面是一段 Python 源码，请用中文简要说明它实现了什么、关键数据结构是什么。\n\n" + src + "\n\n回答："
txt, dt, u = req(q, 200, "长上下文总结")
print("---- 输出前 600 字 ----")
print(txt[:600])
print("----")

# 2) 短上下文 decode（对比历史 13.5 tok/s）
short = "请用中文写一段关于稀疏注意力的说明。" * 20
txt2, dt2, u2 = req(short, 128, "短上下文decode")
print("短上下文输出前 200 字:", txt2[:200])
