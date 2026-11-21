#!/usr/bin/env python3
"""judge.py —— 真实源码总结的"自动裁判"（机械可复现部分）。

裁判后端 = DeepSeek（本 agent 自身）；这里把可机械化的部分做出来：
  1) 从源码抽"真值符号表"（类名/函数名，含行号）；
  2) 从模型总结抽标识符；
  3) 给出：关键符号覆盖率、以及**疑似幻觉符号**（总结里像代码符号、但源文件里不存在）。
幻觉符号是最硬的判据：正确总结几乎不会编造本文件不存在的 API 名。

用法（容器内）：python3 judge.py <port> <src> [<src> ...]
"""
import json
import re
import sys
import urllib.request

PROMPT = (
    "下面是一个 Python 源文件，请用中文逐段总结：它的作用、关键类/函数、"
    "它们之间的关系。要具体，不要空话。\n\n```python\n%s\n```\n"
)
DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)", re.M)
CLS_RE = re.compile(r"^\s*class\s+([A-Za-z_]\w*)", re.M)
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{4,}")


def call(port, prompt, max_tokens=900):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=1200) as f:
        o = json.loads(f.read().decode())
    return o["choices"][0]["message"]["content"], o["usage"]


def main():
    port = int(sys.argv[1])
    rows = []
    for path in sys.argv[2:]:
        src = open(path, encoding="utf-8", errors="replace").read()
        classes = CLS_RE.findall(src)
        funcs = DEF_RE.findall(src)
        # 真值里所有出现的标识符（用于判"幻觉"）
        truth_ids = set(IDENT_RE.findall(src))
        summary, usage = call(port, PROMPT % src)
        said = set(IDENT_RE.findall(summary))
        top = [c for c in classes] + [f for f in funcs if not f.startswith("_")][:40]
        top = list(dict.fromkeys(top))
        hit = [s for s in top if s in said]
        miss = [s for s in top if s not in said]
        # 幻觉：总结里"看起来像本文件符号"（有下划线或驼峰）却不在源码中的
        cand = [
            s
            for s in said
            if ("_" in s or re.search(r"[a-z][A-Z]", s))
            and s not in truth_ids
            and s.lower() not in {"python", "sglang", "triton", "cuda", "musa", "roc_m"}
        ]
        rows.append(
            {
                "file": path.split("/")[-1],
                "src_lines": src.count("\n") + 1,
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "n_classes": len(classes),
                "n_funcs": len(funcs),
                "symbol_coverage": "%d/%d" % (len(hit), len(top)),
                "coverage_pct": round(100.0 * len(hit) / max(len(top), 1), 1),
                "missing": miss[:8],
                "phantom_symbols": cand[:10],
                "n_phantom": len(cand),
                "summary_chars": len(summary),
                "summary_head": summary.strip().split("\n")[0][:160],
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    print("=== 汇总 ===")
    print(
        json.dumps(
            {
                "files": len(rows),
                "avg_coverage_pct": round(
                    sum(r["coverage_pct"] for r in rows) / max(len(rows), 1), 1
                ),
                "total_phantom": sum(r["n_phantom"] for r in rows),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
