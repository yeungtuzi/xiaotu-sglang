import json
import urllib.request

URL = "http://127.0.0.1:31004/generate"
payload = {
    "text": "The capital of France is",
    "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
}
req = urllib.request.Request(
    URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=180) as r:
    out = json.load(r)
print("TEXT:", out.get("text", "")[:300])
print("META:", out.get("meta_info", {}).get("completion_tokens"), "tok")
