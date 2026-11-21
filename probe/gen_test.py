"""自然续写测试：不用 ignore_eos、给足长度，看模型能不能写出连贯文本。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
cases = [
    ("续写-技术", "人工智能的发展历程可以概括为以下几个阶段：", 120, False),
    ("续写-故事", "在一个安静的夜晚，工程师打开了终端，屏幕上出现了", 120, False),
    ("问答-首都在哪", "中国的首都是哪座城市？", 60, False),
    ("问答-不强制EOS", "请简单介绍一下什么是注意力机制。", 120, False),
]
for tag, q, n, ign in cases:
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0,
            "ignore_eos": ign}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=200).read())
        u, txt = j.get("usage", {}), j["choices"][0]["text"]
        nb = sum(1 for c in txt if c not in "\n ")
        print(f"[{tag}] ptok={u.get('prompt_tokens')} gtok={u.get('completion_tokens')} "
              f"非空={nb} finish={j['choices'][0].get('finish_reason')}", flush=True)
        print("   ", repr(txt[:200]), flush=True)
    except Exception as ex:
        print(f"[{tag}] FAIL {type(ex).__name__}: {str(ex)[:80]}", flush=True)
