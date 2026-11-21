"""长文语义理解测试（而非精确数字检索）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
ART = (
    "去年冬天，城南开了第一家二十四小时书店。店主是一位退休的中学语文老师，姓陈。"
    "他把自家收藏的八千多册旧书搬进店里，又添了几排木架和十几把藤椅。"
    "书店不卖咖啡，只在角落放一台老式饮水机，免费供应热水。"
    "陈老师说，他开这家店不是为了赚钱，而是希望深夜下班的人有个能坐下来的地方。"
    "起初生意冷清，后来附近医院的夜班护士、出租车司机、赶论文的学生渐渐多了起来。"
    "有人在留言本上写：这里像一间不打烊的客厅。今年春天，书店被评为全市最美阅读空间。"
)


def ask(q, n=120):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["text"]


cases = [
    ("主题", "请用一句话概括这篇文章的主要内容。"),
    ("人物动机", "陈老师为什么要开这家书店？"),
    ("情感态度", "作者对这家书店的态度是赞赏还是批评？"),
    ("细节语义", "哪些人喜欢来这家书店？"),
]
for tag, q in cases:
    ptok, txt = ask(ART + "\n\n" + q)
    print(f"\n[{tag}] ptok={ptok}\n  {txt[-180:]!r}", flush=True)
