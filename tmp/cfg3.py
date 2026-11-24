import json
c=json.load(open("/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json"))
t=c["text_config"]
print("N", len(t))
for k,v in t.items():
    print(f"{k} = {str(v)[:120]}")
