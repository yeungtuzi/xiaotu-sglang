"""A: N token prompt（prefill）；B: N-1 token prompt + 1 decode（同位置）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
BASE = ("请注意记住：蓝色保险箱的密码是 7391。春天的时候，公园里的樱花开得很漂亮，"
        "人们三三两两在湖边散步。夏天雷雨多，街道上积水很深，孩子们喜欢踩着水洼跑来跑去。")


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


open("/home/mccuseradmin/s5000/probe/kv_consist.jsonl", "w").close()
post({"model": "default", "prompt": "预热", "max_tokens": 1, "temperature": 0.0})
print("A:", flush=True)
post({"model": "default", "prompt": BASE + "秋", "max_tokens": 1, "temperature": 0.0})
print("B:", flush=True)
post({"model": "default", "prompt": BASE, "max_tokens": 1, "temperature": 0.0})
print("done")
