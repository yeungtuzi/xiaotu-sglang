"""同一长度，事实句放开头 vs 放末尾。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
FACT = "请注意记住：蓝色保险箱的密码是 7391。"
FILL = ("春天的时候，公园里的樱花开得很漂亮，人们三三两两在湖边散步。夏天雷雨多，街道上积水很深，"
        "孩子们喜欢踩着水洼跑来跑去。秋天的傍晚，天边常常烧起一片橘红色的晚霞，风里带着桂花的味道。"
        "冬天早晨窗户上结了霜，屋里烧着暖气，猫总是趴在暖气片旁边睡觉。")
Q = "\n\n问题：蓝色保险箱的密码是多少？"


def ask(q, n=150):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"]


for nc in (0, 30, 60, 110):
    f = FILL[:nc]
    for tag, prompt in (("事实在前", FACT + f + Q), ("事实在后", f + FACT + Q)):
        ptok, txt = ask(prompt)
        print(f"{tag} 填充{nc:3d}字 ptok={ptok:3d} 答对={'✓' if '7391' in txt else '✗'} "
              f"尾={txt[-50:]!r}", flush=True)
