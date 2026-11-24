import json, time, urllib.request, sys
ids = json.load(open("/h/data/ids_src.json"))["ids"]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
body = {
    "input_ids": ids[:n],
    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
    "return_logprob": True,
    "logprob_start_len": 0,
}
req = urllib.request.Request("http://127.0.0.1:31010/generate",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
out = json.loads(urllib.request.urlopen(req, timeout=900).read())
dt = time.perf_counter() - t0
meta = out.get("meta_info", {})
print(f"prompt={n} tokens  e2e={dt:.2f}s  => {n/dt:.1f} tok/s prefill")
print("e2e_latency(server)=", meta.get("e2e_latency"))
