"""同一位置：一次性 prefill vs 单步 decode，逐层对比（靠 QFNMX_LAYER_PROBE 日志）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


BASE = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩，"
        "湖面上有几只野鸭悠闲地游过。天气渐渐暖和起来，街边的柳树抽出了嫩绿的新芽。")
# 1) 先拿到一个贪心续写 token，构造 T = P + g
g1 = post({"model": "default", "prompt": BASE, "max_tokens": 1, "temperature": 0.0})
tok = g1["choices"][0]["text"]
P = BASE + tok[:-2] if len(tok) > 2 else BASE      # 让 T 的最后一个 token 是 g 的首 token
print("生成首 token:", repr(tok), flush=True)
# 2) A: 对 T 做一次性 prefill（max_tokens=1，只前进一步）
post({"model": "default", "prompt": P, "max_tokens": 1, "temperature": 0.0})
print("A(prefill) 完成", flush=True)
# 3) B: 先 prefill P[:-1]，再让它 decode 一步（这一步就是位置 len(P)-1 的 decode）
post({"model": "default", "prompt": P[:-1], "max_tokens": 2, "temperature": 0.0})
print("B(prefill+decode) 完成", flush=True)
print(f"P token 估计: {len(P)} 字符")
