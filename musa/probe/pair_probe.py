"""精确配对：位置 N 的 hidden state，prefill 一次性 vs decode 单步。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


BASE = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩，"
        "湖面上有几只野鸭悠闲地游过。")
# 先跑一个无关请求，确保探针的首次触发落在它身上
post({"model": "default", "prompt": "预热", "max_tokens": 1, "temperature": 0.0})

g = post({"model": "default", "prompt": BASE, "max_tokens": 1, "temperature": 0.0})
tok = g["choices"][0]["text"]
print("A 路 (prefill N+1):", flush=True)
post({"model": "default", "prompt": BASE + tok, "max_tokens": 1, "temperature": 0.0})
print("B 路 (prefill N + decode):", flush=True)
post({"model": "default", "prompt": BASE, "max_tokens": 2, "temperature": 0.0})
print("done")
