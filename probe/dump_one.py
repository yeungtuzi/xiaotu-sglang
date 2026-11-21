"""发一个请求，然后把 dump 复制成指定文件。"""
import json
import os
import shutil
import sys
import urllib.request

tag = sys.argv[1]
ptok_target = int(sys.argv[2])
prose = open("/home/mccuseradmin/s5000/probe/zh_prose.txt", errors="ignore").read()
# 按 ~0.57 token/字符 估
chars = int(ptok_target / 0.57)
prompt = prose[:chars] + "\n\n人工智能的发展历程可以概括为以下几个阶段："
body = {"model": "default", "prompt": prompt, "max_tokens": 12, "temperature": 0.0}
r = urllib.request.Request("http://127.0.0.1:31004/v1/completions",
                           data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
j = json.loads(urllib.request.urlopen(r, timeout=150).read())
u, txt = j.get("usage", {}), j["choices"][0]["text"]
print(f"[{tag}] ptok={u.get('prompt_tokens')} {txt[:50]!r}", flush=True)
src = "/home/mccuseradmin/s5000/probe/qsa_dump.pt"
if os.path.exists(src):
    shutil.copy(src, f"/home/mccuseradmin/s5000/probe/dump_{tag}.pt")
    print(f"  dumped -> dump_{tag}.pt")
