"""用 echo+logprobs 算模型对固定文本的困惑度：短文本 vs 长文本。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
base = ("春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步、拍照。"
        "孩子们在草地上追逐嬉戏，老人们坐在长椅上晒太阳聊天。远处的山峦被薄雾笼罩。")
for tag, text in (("短(~40tok)", base),
                  ("长(重复3次)", base * 3),
                  ("长(重复6次)", base * 6)):
    body = {"model": "default", "prompt": text, "max_tokens": 0, "temperature": 0.0,
            "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=150).read())
        lp = j["choices"][0].get("logprobs", {})
        toks = lp.get("token_logprobs") or []
        vals = [t for t in toks if isinstance(t, (int, float))]
        if vals:
            ppl = math.exp(-sum(vals) / len(vals))
            print(f"[{tag}] ptok={j['usage']['prompt_tokens']} 计分token={len(vals)} "
                  f"平均logp={sum(vals) / len(vals):.3f} PPL={ppl:.1f}", flush=True)
        else:
            print(f"[{tag}] 无 logprob 返回: {list(lp)[:5]}", flush=True)
    except Exception as ex:
        print(f"[{tag}] FAIL {type(ex).__name__}: {str(ex)[:110]}", flush=True)
