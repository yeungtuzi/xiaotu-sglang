"""让模型生成 800 token 中文长文，检查全程连贯性。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
Q = "写一篇关于中国高铁发展历程的科普文章，要求结构清晰、内容详实。\n\n"
body = {"model": "default", "prompt": Q, "max_tokens": 800, "temperature": 0.0}
r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
j = json.loads(urllib.request.urlopen(r, timeout=280).read())
u, txt = j.get("usage", {}), j["choices"][0]["text"]
print(f"ptok={u.get('prompt_tokens')} gtok={u.get('completion_tokens')} "
      f"finish={j['choices'][0].get('finish_reason')}", flush=True)
print("=== 开头 400 字 ===")
print(txt[:400])
print("=== 结尾 400 字 ===")
print(txt[-400:])
