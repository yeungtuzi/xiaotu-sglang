"""先发 51 token 再发 54 token（前缀相同）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
T = "小明在图书馆借了一本关于天文学的书"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。")
for n in (76, 80):
    body = {"model": "default", "prompt": FILL[:n] + T + "。", "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    print(f"FILL[:{n}] tokens={j['usage']['prompt_tokens']}", flush=True)
