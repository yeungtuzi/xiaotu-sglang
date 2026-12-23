"""逐 token logprob：坏的是尾部还是全体。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
TARGET = "小明在图书馆借了一本关于天文学的书"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")


def run(prompt, tag):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    toks, lps = lp["tokens"], lp["token_logprobs"]
    print(f"\n===== {tag} tokens={len(toks)} =====")
    for i, (t, v) in enumerate(zip(toks, lps)):
        if v is None:
            continue
        mark = "X" if v < -6 else ("?" if v < -3 else " ")
        print(f"  {i:3d} {mark} lp={v:8.3f}  {t!r}")


run(FILL[:75] + TARGET + "。", "52 token（正常）")
run(FILL[:80] + TARGET + "。", "55 token（崩）")
