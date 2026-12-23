"""tokenizer 往返检验：decode(encode(text)) == text ?"""
import sys

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
print("tokenizer:", type(tok).__name__)
TXT = ("春天来了，公园里的樱花开得格外漂亮。人们在湖边散步，孩子们在草地上追逐嬉戏。"
       "老人们坐在长椅上晒太阳，远处的山峦被薄雾笼罩。湖面上有几只野鸭悠闲地游过，"
       "街边的柳树抽出了嫩绿的新芽，花坛里的郁金香也竞相开放。")
for n in (10, 30, 60, 90, 150):
    s = TXT[:n]
    ids = tok(s, return_tensors=None)["input_ids"]
    back = tok.decode(ids, skip_special_tokens=True)
    same = back == s
    print(f"chars={n:3d} tokens={len(ids):3d} 往返一致={'✓' if same else '✗'}")
    if not same:
        print(f"   原文: {s[:60]!r}")
        print(f"   回译: {back[:60]!r}")
