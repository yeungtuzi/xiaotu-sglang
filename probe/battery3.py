"""用内容多样（非重复）的长 prompt 测试是否真的能读上下文。"""
import json
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def ask(q, n=150):
    body = {"model": "default", "prompt": q, "max_tokens": n, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


story = ("李明是一名在杭州工作的软件工程师。他每天早上七点起床，先跑步半小时，然后吃一碗热干面。"
         "上午他通常写代码和处理邮件，中午和同事去楼下的小饭馆吃饭，他最喜欢那里的红烧肉。"
         "下午三点是他固定的代码评审时间，他要求团队每个人都要参加。下班后他会去健身房练一小时，"
         "周末则常常带着女儿去西湖边骑自行车。他计划明年考一个架构师证书，为此每天晚上学习两小时。")
q1 = story + "\n\n问题：李明的女儿最喜欢做什么？如果文中没有提到，请回答“未提及”。"
q2 = story + "\n\n问题：李明每天下午三点做什么？"
q3 = story + "\n\n请用一句话概括上面这段文字。"
for tag, q in (("细节-未提及", q1), ("细节-有提到", q2), ("概括", q3)):
    j = ask(q)
    txt = j["choices"][0]["text"]
    print(f"\n[{tag}] ptok={j['usage']['prompt_tokens']} gtok={j['usage']['completion_tokens']}")
    print("  ", repr(txt[:150]))
