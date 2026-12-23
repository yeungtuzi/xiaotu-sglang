#!/usr/bin/env python3
"""gen.py —— 最小生成器：用 /v1/chat/completions 让模型答一个问题（用于人工/裁判核对正确性）。

用法（远端容器内）：python3 gen.py <port> <mode> [file]
  mode=ask      内置几个探针问题（算术 / 常识 / 代码理解）
  mode=summary  读 <file> 的源码，要求逐段中文总结
"""
import json
import sys
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 31004
MODE = sys.argv[2] if len(sys.argv) > 2 else "ask"
PATH = sys.argv[3] if len(sys.argv) > 3 else None


def chat(messages, max_new_tokens=256, temperature=0.0):
    body = {
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % PORT,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read().decode())
    return out["choices"][0]["message"]["content"], out.get("usage", {})


def main():
    if MODE == "ask":
        qs = [
            "What is 17 * 23? Answer with just the number.",
            "用一句中文解释什么是 RMSNorm。",
            "下面这段 Python 代码做什么？请一句话说明：\n\ndef f(x):\n    return [y for y in x if y % 2 == 0]\n",
        ]
        for q in qs:
            txt, usage = chat([{"role": "user", "content": q}], 384)
            print("=" * 70)
            print("Q:", q.splitlines()[0][:80])
            print("A:", txt.strip()[:1200])
            print("usage:", usage)
        return 0
    if MODE == "summary":
        src = open(PATH, encoding="utf-8", errors="replace").read()
        prompt = (
            "下面是 SGLang 项目里的一个真实 Python 源文件。请用中文逐段总结它的作用、"
            "关键类/函数、以及它们之间的关系。要具体、不要空话。\n\n"
            "```python\n" + src + "\n```\n"
        )
        txt, usage = chat([{"role": "user", "content": prompt}], 1200)
        print(txt.strip())
        print("\nusage:", usage)
        return 0
    print("unknown mode")
    return 2


if __name__ == "__main__":
    sys.exit(main())
