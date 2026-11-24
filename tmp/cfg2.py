import json
c=json.load(open("/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json"))
print("N_KEYS", len(c))
for k,v in c.items():
    s=str(v)
    print(f"{k} = {s[:100]}")
