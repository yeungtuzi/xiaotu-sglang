"""项目基准口径：15K 载荷 + N=1024 + ignore_eos + salt + warmup，流式测 prefill/decode。"""
import argparse
import json
import random
import string
import time
import urllib.request

MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer documents "
    "the memory subsystem behaviour under sustained load. "
)


def make_prompt(target_tokens: int) -> str:
    salt = "".join(random.choices(string.ascii_letters, k=12))
    body = FILLER * max(1, target_tokens // 35)
    return f"[salt {salt}] " + body


def run_once(port: int, prompt: str, n_decode: int):
    body = json.dumps(
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": n_decode,
            "ignore_eos": True,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    n_tok = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            txt = d["choices"][0].get("text") or ""
            if txt:
                if t_first is None:
                    t_first = time.time()
                n_tok += 1
    t_end = time.time()
    return t0, t_first, t_end, n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31003)
    ap.add_argument("--payload", type=int, default=15000)
    ap.add_argument("--n", type=int, default=1024)
    args = ap.parse_args()

    prompt = make_prompt(args.payload)
    print(f"payload chars={len(prompt)} (~{len(prompt)//4} tokens)", flush=True)

    # warmup
    t0, tf, te, nt = run_once(args.port, prompt + " warmup", min(32, args.n))
    print(
        f"warmup: prefill={tf-t0:.2f}s tokens={nt} decode={(nt-1)/max(te-tf,1e-6):.1f} tok/s",
        flush=True,
    )

    t0, tf, te, nt = run_once(args.port, prompt, args.n)
    prefill_t = tf - t0
    decode_t = te - tf
    print(
        f"RESULT payload~{len(prompt)//4}tok n={nt} prefill={prefill_t:.2f}s "
        f"({len(prompt)//4/max(prefill_t,1e-6):.0f} tok/s prefill) "
        f"decode={decode_t:.2f}s ({(nt-1)/max(decode_t,1e-6):.1f} tok/s decode)",
        flush=True,
    )


if __name__ == "__main__":
    main()
