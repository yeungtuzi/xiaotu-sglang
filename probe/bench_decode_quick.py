"""单流 decode 快速基准：warmup + N 次请求，测 tok/s 与每步耗时。"""
import argparse, json, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=31001)
p.add_argument("--model", required=True)
p.add_argument("--outlen", type=int, default=128)
p.add_argument("--n", type=int, default=3)
p.add_argument("--prompt", default="Count from 1 to 100 slowly.")
a = p.parse_args()


def one():
    body = json.dumps({
        "model": a.model, "prompt": a.prompt, "max_tokens": a.outlen,
        "ignore_eos": True, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    n = d["usage"]["completion_tokens"]
    return n, dt


one()  # warmup
rows = []
for _ in range(a.n):
    n, dt = one()
    rows.append((n, dt, n / dt if dt else 0))
for n, dt, tps in rows:
    print(f"[DEC] tokens={n} wall={dt:.2f}s tok_s={tps:.1f} step_ms={dt / n * 1000:.2f}")
best = max(r[2] for r in rows)
print(f"[DEC] best_tok_s={best:.1f}")
