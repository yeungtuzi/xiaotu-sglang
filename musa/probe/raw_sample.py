"""裸 completions + 采样：判断模型本体是否正常。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def gen(prompt, n=120, temp=0.7):
    body = {"model": "default", "prompt": prompt, "max_tokens": n,
            "temperature": temp, "top_k": 20, "top_p": 0.95}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"]


for tag, p in (("谚语", "前人栽树，"),
               ("说明文", "水的沸点与气压有关，"),
               ("小说", "那天夜里下着雨，他推开门，")):
    for t in (0.0, 0.7):
        ptok, txt = gen(p, 100, t)
        print(f"[{tag} T={t}] ptok={ptok} → {txt[:100]!r}", flush=True)
