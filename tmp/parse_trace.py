import gzip, json, sys, collections
p = sys.argv[1]
with gzip.open(p, "rt") as f:
    t = json.load(f)
ev = t["traceEvents"]
kern = collections.Counter()
cpu = collections.Counter()
for e in ev:
    if e.get("ph") != "X" or "dur" not in e:
        continue
    name = e.get("name", "")
    cat = e.get("cat", "")
    if cat in ("kernel", "Kernel", "gpu_user_annotation") or "kernel" in cat.lower():
        kern[name] += e["dur"]
    elif cat in ("cpu_op", "user_annotation", "python_function"):
        cpu[name] += e["dur"]
def show(title, c, n=18):
    tot = sum(c.values())
    print(f"== {title}: total {tot/1000:.1f} ms")
    for k, v in c.most_common(n):
        print(f"{v/1000:9.2f} ms  {100.0*v/tot:5.1f}%  {k[:95]}")
show("CUDA kernels", kern)
show("CPU ops", cpu)
