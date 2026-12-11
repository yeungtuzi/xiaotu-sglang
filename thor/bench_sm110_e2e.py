#!/usr/bin/env python3
"""E2E benchmark & quality verification harness for Qwen4-35B-A3B-NVFP4 on Jetson Thor."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import time
import urllib.request
from typing import Any, Dict, List


def chat_stream(
    url: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    payload = {
        "model": "Qwen4-35B-A3B-NVFP4",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    chunks: List[str] = []
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks.append(txt)
    t1 = time.perf_counter()
    comp_tokens = int((usage or {}).get("completion_tokens", 0) or 0)
    prompt_tokens = int((usage or {}).get("prompt_tokens", 0) or 0)
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    total = t1 - t0
    dec_s = max(total - ttft, 1e-6)
    dec_toks = max(comp_tokens - 1, 0)
    full_text = "".join(chunks)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 4),
        "total_s": round(total, 4),
        "decode_tok_s": round(dec_toks / dec_s, 2) if dec_toks else 0.0,
        "out_tok_s": round(comp_tokens / total, 2),
        "text_preview": full_text[:300],
        "text_tail": full_text[-200:],
    }


def free_mem_snapshot() -> str:
    try:
        return subprocess.check_output(["free", "-h"], text=True).strip()
    except Exception as e:
        return f"err: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8700")
    ap.add_argument("--salt", default="run")
    ap.add_argument("--test-queue", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Warmup call (populates cold JIT / PLE working set slightly, short)
    _ = chat_stream(
        args.url,
        [{"role": "user", "content": f"Warmup {args.salt}: reply OK only."}],
        max_tokens=16,
    )

    # Identical prompt structure (only unique request salt at prefix for fair comparison)
    p_code = (
        f"[ID:{args.salt}-code] Implement a thread-safe LRU cache in Python using "
        "collections.OrderedDict and threading.RLock with O(1) get and put, "
        "capacity validation, and 3 unit tests."
    )
    p_zh = (
        f"[ID:{args.salt}-zh] 请用清晰的中文分四点解释：为什么大语言模型在自回归解码阶段"
        "通常是内存带宽受限（memory-bandwidth bound），以及投机解码（MTP）如何改变这一瓶颈。"
    )
    p_math = (
        f"[ID:{args.salt}-math] Compute step by step: A factory produces 18 widgets per hour "
        "for the first 5 hours and 24 widgets per hour for the next 3 hours. If 15 widgets fail "
        "inspection and the rest are packed into boxes of 9, how many full boxes and leftover "
        "widgets are there? Give the exact numbers clearly at the end."
    )

    bs1_code = chat_stream(args.url, [{"role": "user", "content": p_code}], max_tokens=256)
    bs1_zh = chat_stream(args.url, [{"role": "user", "content": p_zh}], max_tokens=256)
    bs1_math = chat_stream(args.url, [{"role": "user", "content": p_math}], max_tokens=256)

    # bs=2 concurrent decode
    p_b2 = [
        [
            {
                "role": "user",
                "content": (
                    f"[ID:{args.salt}-b2-0] Implement binary search in Python returning the "
                    "leftmost insertion index (bisect_left equivalent) cleanly with edge-case tests."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": (
                    f"[ID:{args.salt}-b2-1] 用中文列出在统一内存架构（Unified Memory）设备"
                    "上部署大模型的三个工程优势和三个需要注意的限制。"
                ),
            }
        ],
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        b2_res = [
            f.result()
            for f in [ex.submit(chat_stream, args.url, m, 256, 0.0) for m in p_b2]
        ]
    wall_b2 = time.perf_counter() - t0
    b2_comp = sum(r["completion_tokens"] for r in b2_res)
    mean_ttft_b2 = sum(r["ttft_s"] for r in b2_res) / 2.0

    # ~2048 token prefill benchmark
    filler = (
        "Jetson AGX Thor unifies CPU and Blackwell SM110 GPU memory across a shared "
        "273 GB/s LPDDR5X fabric with 20 SMs and 32 MB L2 cache. "
    ) * 65
    p_prefill = (
        f"[ID:{args.salt}-pf2k]\n{filler}\nQuestion: Based only on the text above, "
        "state the memory bandwidth, number of SMs, and L2 cache size in one concise sentence."
    )
    pf_res = chat_stream(args.url, [{"role": "user", "content": p_prefill}], max_tokens=32)

    out: Dict[str, Any] = {
        "salt": args.salt,
        "bs1_code": bs1_code,
        "bs1_zh": bs1_zh,
        "bs1_math": bs1_math,
        "bs2_concurrent": {
            "wall_s": round(wall_b2, 4),
            "total_completion_tokens": b2_comp,
            "mean_ttft_s": round(mean_ttft_b2, 4),
            "agg_decode_tok_s": round(
                sum(max(r["completion_tokens"] - 1, 0) for r in b2_res)
                / max(wall_b2 - mean_ttft_b2, 1e-6),
                2,
            ),
            "agg_total_out_tok_s": round(b2_comp / wall_b2, 2),
            "per_req": b2_res,
        },
        "prefill_2k": {
            "prompt_tokens": pf_res["prompt_tokens"],
            "ttft_s": pf_res["ttft_s"],
            "prefill_tok_s": round(pf_res["prompt_tokens"] / max(pf_res["ttft_s"], 1e-6), 1),
            "completion_tokens": pf_res["completion_tokens"],
            "text_preview": pf_res["text_preview"],
        },
        "free_h": free_mem_snapshot(),
    }

    if args.test_queue:
        q_msgs = [
            [
                {
                    "role": "user",
                    "content": (
                        f"[ID:{args.salt}-q{i}] 请简述归并排序的时间复杂度和空间复杂度（第{i}题）。"
                    ),
                }
            ]
            for i in range(4)
        ]
        tq0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            q_res = [
                f.result()
                for f in [ex.submit(chat_stream, args.url, m, 96, 0.0) for m in q_msgs]
            ]
        tq1 = time.perf_counter()
        out["queue_4req_test"] = {
            "all_ok": len(q_res) == 4 and all(r["completion_tokens"] > 0 for r in q_res),
            "wall_s": round(tq1 - tq0, 4),
            "ttfts": [r["ttft_s"] for r in q_res],
            "totals": [r["total_s"] for r in q_res],
            "tokens": [r["completion_tokens"] for r in q_res],
        }

    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
