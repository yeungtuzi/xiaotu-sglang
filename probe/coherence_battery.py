"""实用任务电池：判断贪心输出是否连贯（目标判据）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
pad = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
       "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。") * 6


def ask(q, n=40):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


cases = [
    ("短-首都", "中国的首都是", 10),
    ("短-算术", "12 加 15 等于多少？答：", 10),
    ("中-总结", pad + "\n\n请用一句话总结上面这段话：", 40),
    ("中-问答", pad + "\n\n上面这段文字描写的是什么季节？只答季节名：", 8),
    ("长-续写", pad + pad + "\n\n请接着上文写一句描写春天的话：", 40),
]
for tag, q, n in cases:
    j = ask(q, n)
    print(f"[{tag}] ptok={j['usage']['prompt_tokens']:3d} → {j['choices'][0]['text'][:80]!r}",
          flush=True)
