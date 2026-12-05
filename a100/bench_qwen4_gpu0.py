#!/usr/bin/env python3
"""Quick speed test for the GPU0 Qwen4-35B-A3B (xiaotu-sglang, SM80) instance.

Protocol (fixed, comparable):
- Prefill: cold (uuid prompt, cached_tokens==0), lengths 1K/4K, 2 reps, take last warm one.
- Decode: bs=1,2,4,8; max_tokens=128; greedy; wall = end_of_stream - request_send;
  per-stream tps = (ctok-1)/decode_s; agg = sum(ctok-1)/max(decode_s); TPOT median.
"""
import json, statistics, sys, time, uuid, urllib.request, concurrent.futures

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8701"
KEY = sys.argv[2]
MODEL = "Qwen4-35B-A3B"
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def post(body, timeout=600):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
        "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter()
    with OP.open(req, timeout=timeout) as r:
        raw = r.read().decode()
    return raw, t0

FILLER = ("The following is a long technical memo on PCIe fabrics, NUMA locality and DMA ring design. "
          "Keep every section internally consistent and use precise terminology. ")
def cold_prompt(target):
    u = uuid.uuid4().hex
    s = f"Session {u}. " + FILLER
    while len(s) < target * 4:   # ~4 chars/token heuristic for en
        s = f"Session {u}. " + FILLER * (len(s) // len(FILLER) + 1)
    return s[: target * 4] + f"\n\nSummarize section 1 of session {u} in one sentence."

def stream_once(prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
        "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter(); ttft = None; usage = None; chunks = 0; text = []
    with OP.open(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            j = json.loads(d)
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                dd = c.get("delta") or {}
                piece = (dd.get("content") or "") + (dd.get("reasoning_content") or "")
                if piece:
                    if ttft is None: ttft = time.perf_counter() - t0
                    chunks += 1; text.append(piece)
    t1 = time.perf_counter()
    ctok = int((usage or {}).get("completion_tokens", chunks))
    dec = max(1e-6, t1 - t0 - (ttft or 0))
    return {"ctok": ctok, "ttft_ms": round((ttft or 0)*1000, 1), "decode_s": dec,
            "tpot_ms": round(dec*1000/max(1, ctok-1), 2), "wall_s": round(t1-t0, 3),
            "tps": round((ctok-1)/dec, 2)}

print("== PREFILL (cold, cached_tokens==0)")
pf = {}
for n in (1024, 4096):
    best = []
    for rep in range(2):
        p = cold_prompt(1) if False else None
        u = uuid.uuid4().hex
        body_txt = (f"Session {u}.\n" + FILLER * ((n*4)//len(FILLER)+1))[: n*4]
        prompt = body_txt + f"\n\nReply with exactly: OK {u}"
        raw, t0 = post({"model": MODEL, "messages": [{"role":"user","content":prompt}],
                        "max_tokens": 8, "temperature": 0, "stream": False,
                        "ignore_eos": True})
        dt = time.perf_counter() - t0
        j = json.loads(raw); ptok = j["usage"]["prompt_tokens"]; cached = j["usage"].get("prompt_tokens_details") or {}
        hit = (cached or {}).get("cached_tokens", 0) if isinstance(cached, dict) else 0
        tps = ptok / dt
        best.append({"req": n, "prompt_tokens": ptok, "u": u, "cache_hit": hit,
                     "wall_s": round(dt,3), "tps": round(tps,1)})
        print(f"  len~{n} rep{rep}: ptok={ptok} hit={hit} wall={dt:.3f}s prefill={tps:,.1f} tok/s")
    warm = best[-1]
    pf[n] = warm

print("== DECODE (greedy, max_tokens=128; prefix-cache independent: unique uuid)")
rows = []
for bs in (1, 2, 4, 8):
    prompts = [f"Run {uuid.uuid4().hex}: write a long detailed technical memo about PCIe DMA ring buffers, NUMA affinity and copy engines. Do not stop early." for _ in range(bs)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        rs = list(ex.map(lambda p: stream_once(p, 128), prompts))
    wall = time.perf_counter() - t0
    agg = sum(max(0, r["ctok"]-1) for r in rs) / max(r["decode_s"] for r in rs)
    row = {"bs": bs, "ttft_ms_med": statistics.median([r["ttft_ms"] for r in rs]),
           "per_stream_tps_med": round(statistics.median([r["tps"] for r in rs]), 2),
           "agg_decode_tps": round(agg, 2), "tpot_ms_med": statistics.median([r["tpot_ms"] for r in rs]),
           "wall_s": round(wall,2), "tok_total": sum(r["ctok"] for r in rs)}
    rows.append(row)
    print(f"  bs={bs}: TTFT={row['ttft_ms_med']:.0f}ms  per-stream={row['per_stream_tps_med']:.2f}  agg_decode={row['agg_decode_tps']:.2f}  TPOT={row['tpot_ms_med']:.1f}ms")

out = {"base": BASE, "prefill": pf, "decode": rows, "ts": time.strftime("%F %T")}
print(json.dumps(out))
