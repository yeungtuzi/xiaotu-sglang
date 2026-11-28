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
PROMPT = ("请用中文分点解释：为什么在 GPU 上做 MoE 推理时，专家权重需要在 host 与 device 之间搬运？"
          "请给出至少 5 点，每点不超过 30 字。")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out.json"
    body = {
        "text": PROMPT,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 24},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    text = data.get("text", "")
    meta = data.get("meta_info", {})
    print(f"out={out} n_tokens={meta.get('completion_tokens')} "
          f"prompt_tokens={meta.get('prompt_tokens')}", flush=True)
    print("TEXT>>>", text.replace("\n", "\\n"), flush=True)
    with open(out, "w") as f:
        json.dump({"text": text, "meta": meta}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
