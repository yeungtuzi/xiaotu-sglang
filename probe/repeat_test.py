"""复述测试：检验输入感知是否正常，覆盖不同长度。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
S1 = "春天来了，公园里的樱花开得很漂亮。"
S2 = S1 + "人们在湖边散步，孩子们在草地上追逐嬉戏。"
S3 = S2 + "老人们坐在长椅上晒太阳，远处的山峦被薄雾笼罩。"
S4 = S3 + "湖面上有几只野鸭悠闲地游过，街边的柳树抽出了嫩绿的新芽。"


def ask(q, n=160):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"]


for tag, s in (("短1", S1), ("中2", S2), ("中3", S3), ("长4", S4)):
    q = f"请原样重复下面这句话，不要添加任何其他内容：\n{s}"
    ptok, txt = ask(q)
    ok = s in txt
    print(f"[{tag}] ptok={ptok:3d} 完整复述={'✓' if ok else '✗'} 输出={txt[-110:]!r}", flush=True)
