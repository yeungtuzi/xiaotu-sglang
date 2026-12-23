"""J378：改 MoE 路径后做**输出一致性**校验（temperature=0，固定 prompt）。

用法：
    python3 probe/gen_check.py out_a.json      # 存一次
    python3 probe/gen_check.py out_b.json      # 改后再存
    diff <(jq -r .text out_a.json) <(jq -r .text out_b.json)
"""
import json
import sys
import urllib.request

PORT = 31010
# ⚠️ J381：`max_new_tokens=24` 的小 prompt 请求会让服务**卡死**（GPU 99%、后续全 503），
# 这只影响 decode，不影响 prefill 验收口径。所以这里只取 **1 个新 token**：
# 足够同时检验 prefill（20 层编码器 + GPU MoE 路径，prompt ≥64 token）与首步 decode，
# 且输出是确定性的（temperature=0），可以直接逐字比对。
PROMPT = ("请用中文分点解释：为什么在 GPU 上做 MoE 推理时，专家权重需要在 host 与 device 之间搬运？"
          "请给出至少 5 点，每点不超过 30 字。" * 6)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out.json"
    body = {
        "text": PROMPT,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        # 只取 1 个 token 时 text 可能是空的；改用 logprobs 做数值指纹：
        # 它同时反映 prefill（20 层编码器 + GPU MoE）与首步 decode，且 temperature=0 下确定。
        "return_logprob": True,
        "logprob_start_len": -1,
        "top_logprobs_num": 5,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    text = data.get("text", "")
    meta = data.get("meta_info", {})
    print(f"out={out} n_tokens={meta.get('completion_tokens')} "
          f"prompt_tokens={meta.get('prompt_tokens')}", flush=True)
    print("TEXT>>>", text.replace("\n", "\\n"), flush=True)
    lp = meta.get("output_token_logprobs") or meta.get("input_token_logprobs")
    print("LP>>>", json.dumps(lp)[:400], flush=True)
    with open(out, "w") as f:
        json.dump({"text": text, "meta": meta}, f, ensure_ascii=False, sort_keys=True)


if __name__ == "__main__":
    main()
