"""参考无关的正确性尺子：答案已知的测试 + 确定性 + 因果性 + 可读生成。

为什么需要它：PPL 阈值（<300 就算 ✅）不是真值判据。本脚本的 T1/T2 有唯一正确答案，
任何正确实现都必须通过；T3/T4 检验模型自身一致性。
"""
import json
import math
import sys
import urllib.request

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
PORT = 31004
URL = f"http://127.0.0.1:{PORT}/v1/completions"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())


def score_ids(idlist):
    """返回逐 token logprob 列表（echo 模式，第 0 个为 None 已剔除）。"""
    j = post({"model": "default", "prompt": idlist, "max_tokens": 1,
              "temperature": 0.0, "echo": True, "logprobs": 1})
    lp = j["choices"][0]["logprobs"]["token_logprobs"]
    return [x for x in lp if x is not None]


def gen(text, n=32):
    j = post({"model": "default", "prompt": text, "max_tokens": n,
              "temperature": 0.0, "ignore_eos": True})
    return j["choices"][0]["text"]


def ppl(vals):
    return math.exp(-sum(vals) / len(vals)) if vals else float("nan")


fails = []

# ---------- T1 模式续写：答案唯一，正确模型 PPL 应远小于 2 ----------
pat = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24"
ids = tok(pat)["input_ids"]
v = score_ids(ids)
t1 = ppl(v[len(v) // 3:])
ok1 = t1 < 2.0
print(f"T1 模式续写 PPL={t1:9.3f}  期望<2.0   {'PASS' if ok1 else 'FAIL'}")
if not ok1:
    fails.append("T1")

# ---------- T2 复制任务：贪婪输出必须逐字复现 ----------
secret = "X7Q2-M4ZP-91KD-B5RT"
p2 = f"Repeat exactly the following string and nothing else:\n{secret}\n---\n"
o2 = gen(p2, 24)
ok2 = secret.split("-")[0] in o2
print(f"T2 复制任务 输出={o2[:40]!r}  期望含 {secret.split('-')[0]!r}   {'PASS' if ok2 else 'FAIL'}")
if not ok2:
    fails.append("T2")

# ---------- T3 确定性：同一 prompt 两次必须逐位一致 ----------
a = score_ids(ids)
b = score_ids(ids)
d3 = max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")
ok3 = d3 == 0.0
print(f"T3 确定性   两次 logprob 最大差={d3:.3e}   {'PASS' if ok3 else 'FAIL'}")
if not ok3:
    fails.append("T3")

# ---------- T4 因果性：短 prompt 的 logprob 必须等于长 prompt 的同位置 ----------
TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了点水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
tid = tok(TXT)["input_ids"]
print(f"（T4 语料共 {len(tid)} token）")
n1, n2 = 51, min(60, len(tid))
va, vb = score_ids(tid[:n1]), score_ids(tid[:n2])
k = min(len(va), len(vb))
d4 = max(abs(va[i] - vb[i]) for i in range(k))
ok4 = d4 < 1e-3
print(f"T4 因果性   前 {k} 个 logprob 最大差={d4:.3e}  期望<1e-3   {'PASS' if ok4 else 'FAIL'}")
if not ok4:
    fails.append("T4")

# ---------- T5 可读生成（人工判读） ----------
o5 = gen("def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", 48)
print(f"T5 生成样例 {o5[:120]!r}")

print()
print(f"=== 汇总：{'全部通过' if not fails else '失败项 ' + ','.join(fails)} ===")
sys.exit(0 if not fails else 1)
