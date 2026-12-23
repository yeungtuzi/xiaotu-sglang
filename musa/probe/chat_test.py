"""用 chat/completions 正确接口测试。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/chat/completions"
ART = (
    "去年冬天，城南开了第一家二十四小时书店。店主是一位退休的中学语文老师，姓陈。"
    "他把自家收藏的八千多册旧书搬进店里，又添了几排木架和十几把藤椅。"
    "书店不卖咖啡，只在角落放一台老式饮水机，免费供应热水。"
    "陈老师说，他开这家店不是为了赚钱，而是希望深夜下班的人有个能坐下来的地方。"
    "起初生意冷清，后来附近医院的夜班护士、出租车司机、赶论文的学生渐渐多了起来。"
    "有人在留言本上写：这里像一间不打烊的客厅。今年春天，书店被评为全市最美阅读空间。"
)


def chat(user, n=300):
    body = {"model": "default", "messages": [{"role": "user", "content": user}],
            "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["message"]["content"]


cases = [
    ("知识", "中国的首都是哪里？只回答城市名。", 40),
    ("算术", "12 加 15 等于多少？", 300),
    ("长文-主题", ART + "\n\n请用一句话概括这篇文章的主要内容。", 300),
    ("长文-动机", ART + "\n\n陈老师为什么要开这家书店？", 300),
]
for tag, q, n in cases:
    ptok, txt = chat(q, n)
    print(f"\n[{tag}] ptok={ptok}\n  {txt[-200:]!r}", flush=True)
