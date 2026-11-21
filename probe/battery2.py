"""加大 max_tokens，看推理块之后的正式回答。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
pad = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。") * 6


def ask(q, n=200):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


for tag, q in (("短-首都", "中国的首都是"),
               ("短-算术", "12 加 15 等于多少？"),
               ("中-问答", pad + "\n\n上面这段文字描写的是什么季节？")):
    j = ask(q)
    txt = j["choices"][0]["text"]
    print(f"\n[{tag}] ptok={j['usage']['prompt_tokens']} gtok={j['usage']['completion_tokens']}")
    print("  头:", repr(txt[:60]))
    print("  尾:", repr(txt[-120:]))
