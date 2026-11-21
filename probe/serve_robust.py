"""服务鲁棒性验证：确定性 + 并发 + 长输出。"""
import concurrent.futures as cf
import json
import time
import urllib.request

PORT = 31004
URL = f"http://127.0.0.1:{PORT}/generate"


def gen(prompt, n=64):
    payload = {
        "text": prompt,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "ignore_eos": True},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out.get("text", ""), out.get("meta_info", {}), time.time() - t0


print("== 确定性（同 prompt 两次）")
a, ma, _ = gen("The capital of France is", 24)
b, _, _ = gen("The capital of France is", 24)
print("  一致:", a == b, "|", a[:60].replace("\n", " "))

print("== 并发 4 路（各 256 token）")
t0 = time.time()
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(gen, f"Explain the history of computing, part {i}.\n", 256) for i in range(4)]
    res = [f.result() for f in futs]
dt = time.time() - t0
tokens = sum(r[1].get("completion_tokens", 0) for r in res)
print(f"  总 token={tokens} 墙钟={dt:.1f}s 聚合={tokens / dt:.1f} tok/s")
for i, r in enumerate(res):
    print(f"  [{i}] {r[0][:50].replace(chr(10), ' ')}")

print("== 长输出单路（1024 token）")
txt, meta, dt = gen("Write a detailed essay about the ocean.\n", 1024)
print(f"  completion_tokens={meta.get('completion_tokens')} 墙钟={dt:.1f}s "
      f"速度={meta.get('completion_tokens', 0) / dt:.2f} tok/s")
print("  head:", txt[:60].replace("\n", " "))
