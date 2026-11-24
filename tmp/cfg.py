import json
p="/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json"
c=json.load(open(p))
ks=[k for k in c if "enc" in k.lower() or "dec" in k.lower() or "layer" in k.lower() or "compress" in k.lower()]
print("KEYS:", ks)
print({k:c[k] for k in ks})
