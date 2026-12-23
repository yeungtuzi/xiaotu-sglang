import json
import sys
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "31003"
URL = f"http://127.0.0.1:{port}/generate"
payload = {
    "text": "The capital of France is",
    "sampling_params": {"temperature": 0.0, "max_new_tokens": 24},
}
req = urllib.request.Request(
    URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=300) as r:
    out = json.load(r)
print("TEXT:", out.get("text", "")[:200])
