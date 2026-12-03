import json, time, urllib.request
URL = "http://127.0.0.1:31010/generate"
code = open("/h/probe/code8k.txt").read()
prompt = "请用中文总结下面这段源码的作用与设计，约 150 字。\n```python\n" + code + "\n```\n"
body = json.dumps({"text": prompt, "stream": True,
                   "sampling_params": {"max_new_tokens": 1, "temperature": 0.0,
                                       "ignore_eos": True}}).encode()
req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
n = 0
for line in urllib.request.urlopen(req, timeout=900):
    s = line.decode("utf-8", "ignore").strip()
    if not s.startswith("data:"):
        continue
    n += 1
    if n == 1:
        print("TTFT=%.2fs" % (time.perf_counter() - t0), flush=True)
print("done chunks=%d wall=%.2fs" % (n, time.perf_counter() - t0), flush=True)
