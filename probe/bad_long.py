"""对"坏" prompt 生成长文本，看是否只是局部退化后恢复。"""
import json
import urllib.request

prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
prompt = prose[:70] + "\n\n人工智能的发展历程可以概括为以下几个阶段："
body = {"model": "default", "prompt": prompt, "max_tokens": 200, "temperature": 0.0}
r = urllib.request.Request("http://127.0.0.1:31004/v1/completions",
                           data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
j = json.loads(urllib.request.urlopen(r, timeout=200).read())
txt = j["choices"][0]["text"]
print(f"ptok={j['usage']['prompt_tokens']} gtok={j['usage']['completion_tokens']}")
print("--- 全文 ---")
print(txt)
