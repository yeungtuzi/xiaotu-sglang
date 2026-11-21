"""解析 SGLang profiler trace：按 kernel/CPU op 聚合耗时（只统计 decode 稳态窗口）。"""
import gzip, json, sys, collections

path = sys.argv[1]
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data["traceEvents"] if isinstance(data, dict) else data
gpu = collections.Counter(); gpu_n = collections.Counter()
cpu = collections.Counter(); cpu_n = collections.Counter()
for e in ev:
    if e.get("ph") != "X":
        continue
    name = e.get("name", "")
    dur = e.get("dur", 0)
    cat = e.get("cat", "")
    if cat == "kernel":
        gpu[name] += dur; gpu_n[name] += 1
    elif cat in ("cpu_op", "user_annotation", "python_function") and dur > 20:
        cpu[name] += dur; cpu_n[name] += 1
print("=== GPU kernel top15（总 ms / 次数 / 平均 µs）===", flush=True)
for k, v in gpu.most_common(15):
    print(f"{v/1e3:8.1f} ms  n={gpu_n[k]:6d}  avg={v/max(1,gpu_n[k]):7.1f} µs  {k[:64]}", flush=True)
print(f"GPU kernel 合计: {sum(gpu.values())/1e3:.1f} ms", flush=True)
print("\n=== CPU op top12 ===", flush=True)
for k, v in cpu.most_common(12):
    print(f"{v/1e3:8.1f} ms  n={cpu_n[k]:6d}  avg={v/max(1,cpu_n[k]):7.1f} µs  {k[:64]}", flush=True)
