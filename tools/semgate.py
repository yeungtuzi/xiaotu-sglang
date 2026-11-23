#!/usr/bin/env python3
"""语义闸门：用同一段真实源码 input_ids 生成固定长度文本，打印解码结果，便于跨栈对比。
用法（容器内）：python3 semgate.py --port 31004 --ids /path/ids_src.json [--n 512] [--maxnew 96]
"""
import argparse, json, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--ids", required=True)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--maxnew", type=int, default=96)
ap.add_argument("--model", default="/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4")
a = ap.parse_args()

ids = json.load(open(a.ids))["ids"][: a.n]
body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": a.maxnew, "ignore_eos": True}}
req = urllib.request.Request("http://127.0.0.1:%d/generate" % a.port,
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
out = r.get("output_ids") or []
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
print("PROMPT_TAIL:", repr(tok.decode(ids[-40:])))
print("GEN:", repr(tok.decode(out)[:600]))
