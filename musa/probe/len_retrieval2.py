"""重测检索：max_tokens=300，在全文里找密码。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
FACT = "请注意记住：蓝色保险箱的密码是 7391。"
FILL = [
    "春天的时候，公园里的樱花开得很漂亮，人们三三两两在湖边散步。",
    "夏天雷雨多，街道上积水很深，孩子们喜欢踩着水洼跑来跑去。",
    "秋天的傍晚，天边常常烧起一片橘红色的晚霞，风里带着桂花的味道。",
    "冬天早晨窗户上结了霜，屋里烧着暖气，猫总是趴在暖气片旁边睡觉。",
    "菜市场里很热闹，卖鱼的大叔嗓门最大，蔬菜摊上的青菜还带着露水。",
    "地铁站早高峰人挤人，广播反复提醒乘客先下后上、注意安全。",
    "图书馆三楼靠窗的位置最抢手，下午常常一座难求。",
    "老城区的巷子很窄，墙上爬满了爬山虎，拐角处有一家修表的小店。",
]
Q = "\n\n问题：蓝色保险箱的密码是多少？"


def ask(q):
    body = {"model": "default", "prompt": q, "max_tokens": 300, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"], j["usage"]["completion_tokens"]


for n_fill in (0, 2, 4, 8):
    prompt = FACT + "".join(FILL[:n_fill]) + Q
    ptok, txt, gtok = ask(prompt)
    ok = "7391" in txt
    print(f"填充{n_fill} ptok={ptok:3d} gtok={gtok:3d} 答对={'✓' if ok else '✗'} "
          f"尾={txt[-90:]!r}", flush=True)
