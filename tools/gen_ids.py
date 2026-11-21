#!/usr/bin/env python3
"""gen_ids.py —— 用模型自带 tokenizer 把文本切成 token id（在容器内跑，结果存本地）。

用法：
  python3 tools/gen_ids.py <本地文本文件> <本地输出.json> [--min-tokens N]

输出 JSON: {"text_sha1":..., "n":..., "ids":[...]}
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R   # noqa: E402
import put as P  # noqa: E402

MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
REMOTE = "/home/mccuseradmin/s5000/transfer/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--min-tokens", type=int, default=0)
    a = ap.parse_args()
    data = open(a.text, "rb").read()
    sha = hashlib.sha1(data).hexdigest()
    rpath = REMOTE + "tok_in.txt"
    P.put(a.text, rpath)
    script = (
        "import json,sys\n"
        "from transformers import AutoTokenizer\n"
        "t=AutoTokenizer.from_pretrained('%s',trust_remote_code=True)\n"
        "s=open('%s',encoding='utf-8',errors='replace').read()\n"
        "ids=t(s,add_special_tokens=False)['input_ids']\n"
        "print('__IDS__'+json.dumps(ids))\n" % (MODEL, rpath)
    )
    open("/dev/null", "w")
    py = os.environ.get("SGL_PY", "/root/.virtualenvs/sglang-default/bin/python")
    r, out = R.run("%s - <<'PYEOF'\n%s\nPYEOF" % (py, script), timeout=180)
    line = [l for l in out.splitlines() if l.startswith("__IDS__")]
    if not line:
        print("tokenize failed:\n%s" % out[-1500:], file=sys.stderr)
        return 3
    ids = json.loads(line[-1][len("__IDS__"):])
    if a.min_tokens and len(ids) < a.min_tokens:
        print("warning: only %d tokens (< %d)" % (len(ids), a.min_tokens))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"text_sha1": sha, "n": len(ids), "ids": ids}, open(a.out, "w"))
    print("ids=%d -> %s" % (len(ids), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
