"""J394：改过 MLA epilogue 之后，先确认**输出确定性**没被破坏。

做法：同一 prompt、temperature=0、max_new_tokens=1，连发 3 次，
比对 (prompt_tokens, completion_token, finish_reason) 以及 `meta_info` 里
prefill 的 prompt_tokens 是否完全一致。
"""
import json
import sys
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 31010
PROMPT = "Explain, in careful technical detail, how a paged KV cache works in a modern " * 12


def ask(tag):
    body = json.dumps({
        "text": PROMPT,
        "temperature": 0.0,
        "max_new_tokens": 1,
        "top_p": 1.0,
        "ignore_eos": False,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    mi = d.get("meta_info", {})
    out = {
        "tag": tag,
        "text": d.get("text"),
        "prompt_tokens": mi.get("prompt_tokens"),
        "completion_tokens": mi.get("completion_tokens"),
        "finish_reason": mi.get("finish_reason"),
        "input_ids_head": (mi.get("input_ids") or [])[:6],
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    outs = [ask(f"run{i}") for i in range(3)]
    key = lambda o: (o["text"], o["prompt_tokens"], o["completion_tokens"],
                     o["finish_reason"], tuple(o["input_ids_head"] or ()))
    same = len({key(o) for o in outs}) == 1
    print("DETERMINISTIC" if same else "NON-DETERMINISTIC", flush=True)
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
