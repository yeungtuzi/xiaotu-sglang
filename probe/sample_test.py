"""用模型推荐的采样参数测试（而非贪心）。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/chat/completions"
ART = (
    "去年冬天，城南开了第一家二十四小时书店。店主是一位退休的中学语文老师，姓陈。"
    "他把自家收藏的八千多册旧书搬进店里。书店不卖咖啡，只在角落放一台老式饮水机。"
    "陈老师说，他开这家店不是为了赚钱，而是希望深夜下班的人有个能坐下来的地方。"
    "后来附近医院的夜班护士、出租车司机、赶论文的学生渐渐多了起来。"
)
CFG = {"temperature": 0.7, "top_k": 20, "top_p": 0.95}


def chat(user, n=400, cfg=None):
    body = {"model": "default", "messages": [{"role": "user", "content": user}],
            "max_tokens": n}
    body.update(cfg or CFG)
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"], j["choices"][0]["message"]["content"]


for tag, q in (("首都", "中国的首都是哪里？"),
               ("算术", "小明有 12 个苹果，又买了 15 个，一共有多少个？"),
               ("长文", ART + "\n\n请用一句话概括这段话。")):
    ptok, txt = chat(q)
    print(f"\n[{tag}] ptok={ptok}\n  {txt[-220:]!r}", flush=True)
