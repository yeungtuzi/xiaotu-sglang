"""干净中文长 prompt 直接生成，人工可判读。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
base = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩，"
        "湖面上有几只野鸭悠闲地游过。天气渐渐暖和起来，街边的柳树抽出了嫩绿的新芽。")
for tag, pad in (("短(~40tok)", ""), ("中(重复2次)", base), ("长(重复4次)", base * 3)):
    q = pad + "\n\n请接着上文，写一段描写春天景色的文字："
    body = {"model": "default", "prompt": q, "max_tokens": 60, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=200).read())
    txt = j["choices"][0]["text"]
    digits = sum(c.isdigit() for c in txt) / max(len(txt), 1)
    print(f"[{tag}] ptok={j['usage']['prompt_tokens']:3d} 数字比={digits:.2f} 输出={txt[:100]!r}",
          flush=True)
