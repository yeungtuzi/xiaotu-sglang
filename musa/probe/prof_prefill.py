"""抓一次 15K prefill 的 trace，并按内核名聚合自耗时。"""
import glob, json, os, time
import requests

U = "http://127.0.0.1:31000"
TR = "/home/mccuseradmin/s5000/probe/traces"
H = {}
key = os.environ.get("ADMIN_KEY")
if key:
    H["Authorization"] = f"Bearer {key}"

for _ in range(120):
    try:
        if requests.get(f"{U}/health", timeout=3).status_code == 200:
            break
    except Exception:
        pass
    time.sleep(3)
print("ready", flush=True)

payload = json.loads(open("/home/mccuseradmin/s5000/qfn15k.jsonl").readline())
text = payload.get("text") or payload.get("prompt") or payload.get("input")
print("prompt chars:", len(text), flush=True)

requests.post(f"{U}/generate", json={"text": "预热" * 20,
              "sampling_params": {"max_new_tokens": 8, "temperature": 0}}, timeout=300)
print("warmup done", flush=True)

r = requests.post(f"{U}/start_profile", timeout=60, headers=H)
print("start_profile", r.status_code, r.text[:100], flush=True)
requests.post(f"{U}/generate", json={"text": text,
              "sampling_params": {"max_new_tokens": 4, "temperature": 0, "ignore_eos": True}},
              timeout=600)
r = requests.post(f"{U}/stop_profile", timeout=300, headers=H)
print("stop_profile", r.status_code, r.text[:100], flush=True)
time.sleep(6)

files = sorted(glob.glob(os.path.join(TR, "**", "*.json*"), recursive=True))
print("traces:", files[-2:], flush=True)
if not files:
    raise SystemExit(0)
data = json.load(open(files[-1]))
ev = data.get("traceEvents") or data
agg = {}
for e in ev:
    if e.get("ph") == "X" and e.get("cat") in ("kernel", "Kernel", "MUSA"):
        nm = e.get("name", "?")[:70]
        agg[nm] = agg.get(nm, 0.0) + float(e.get("dur", 0.0))
tot = sum(agg.values())
print(f"total kernel us={tot:.0f}", flush=True)
for nm, v in sorted(agg.items(), key=lambda kv: -kv[1])[:15]:
    print(f"{v/1000.0:9.1f} ms  {100*v/max(tot,1):5.1f}%  {nm}", flush=True)
