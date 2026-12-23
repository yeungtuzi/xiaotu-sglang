"""同一请求发两次，比较逐层 rowabs 的差异 = 内核非确定性噪声。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
BASE = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。")


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


P = "/home/mccuseradmin/s5000/probe/row_probe.jsonl"
for i in range(2):
    open(P, "a").close()
    mark = sum(1 for _ in open(P))
    post({"model": "default", "prompt": BASE, "max_tokens": 1, "temperature": 0.0})
    globals()[f"m{i}"] = mark
print("done")
