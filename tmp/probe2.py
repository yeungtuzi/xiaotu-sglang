import json, time, urllib.request, sys
ids = json.load(open("/h/data/ids_src.json"))["ids"]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
body = {"input_ids": ids[:n],
        "sampling_params": {"max_new_tokens": 2, "temperature": 0.0, "ignore_eos": True}}
req = urllib.request.Request("http://127.0.0.1:31010/generate",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
out = json.loads(urllib.request.urlopen(req, timeout=900).read())
dt = time.perf_counter() - t0
print(f"prompt={n} e2e={dt:.2f}s ids={out.get('output_ids')}")
