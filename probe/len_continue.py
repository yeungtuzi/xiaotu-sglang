"""自然文本续写，扫长度，判断连贯性。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
TXT = ("春天来了，公园里的樱花开得格外漂亮。人们在湖边散步，孩子们在草地上追逐嬉戏。"
       "老人们坐在长椅上晒太阳，远处的山峦被薄雾笼罩。湖面上有几只野鸭悠闲地游过，"
       "街边的柳树抽出了嫩绿的新芽，花坛里的郁金香也竞相开放。")


def gen(prompt, n=60):
    body = {"model": "default", "prompt": prompt, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"]


for n_chars in (30, 60, 90, 120, 160, 200):
    p = TXT[:n_chars]
    ptok, txt = gen(p)
    digits = sum(c.isdigit() for c in txt) / max(len(txt), 1)
    print(f"chars={n_chars:3d} ptok={ptok:3d} 数字比={digits:.2f} → {txt[:70]!r}", flush=True)
