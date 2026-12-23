"""用 PPL 精确定位长度悬崖。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
base = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩。")
long_text = base * 8
for n_chars in (120, 160, 200, 240, 280, 320, 400, 500):
    text = long_text[:n_chars]
    body = {"model": "default", "prompt": text, "max_tokens": 1, "temperature": 0.0,
            "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=120).read())
        vals = [t for t in (j["choices"][0].get("logprobs", {}).get("token_logprobs") or [])
                if isinstance(t, (int, float))]
        if vals:
            ppl = math.exp(-sum(vals) / len(vals))
            print(f"chars={n_chars:4d} ptok={j['usage']['prompt_tokens']:4d} PPL={ppl:9.2f}",
                  flush=True)
    except Exception as ex:
        print(f"chars={n_chars} FAIL {type(ex).__name__}", flush=True)
