"""干净自然中文 prompt（非 markdown/报告体），不同长度。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
base = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩，"
        "湖面上有几只野鸭悠闲地游过，偶尔掠过水面带起一圈圈涟漪。天气渐渐暖和起来，"
        "街边的柳树抽出了嫩绿的新芽，花坛里的郁金香也竞相开放，整个城市都洋溢着春天的气息。")
cases = [
    ("短(约40tok)", "春天来了，公园里的樱花开得格外漂亮。人们纷纷走出家门赏花。\n\n请接着写一段描写春天景色的文字："),
    ("中(约150tok)", base + "\n\n请接着写一段描写春天景色的文字："),
    ("中+问", base + "\n\n上面这段文字描写的是哪个季节？只答季节名。"),
    ("长(重复4段)", base * 4 + "\n\n上面这段文字描写的是哪个季节？只答季节名。"),
]
for tag, q in cases:
    body = {"model": "default", "prompt": q, "max_tokens": 80, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=150).read())
    u, txt = j.get("usage", {}), j["choices"][0]["text"]
    d = sum(c.isdigit() for c in txt) / max(len(txt), 1)
    print(f"[{tag}] ptok={u.get('prompt_tokens'):4d} 数字比={d:.2f} {txt[:90]!r}", flush=True)
