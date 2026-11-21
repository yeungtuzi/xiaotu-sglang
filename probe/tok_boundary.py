"""看 76/77 字边界处新增的 token。"""
from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
TARGET = "小明在图书馆借了一本关于天文学的书"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")
ids76 = tok(FILL[:76] + TARGET + "。")["input_ids"]
ids77 = tok(FILL[:77] + TARGET + "。")["input_ids"]
print("len76 =", len(ids76), " len77 =", len(ids77))
print("FILL[70:85] =", repr(FILL[70:85]))
print("FILL[76] =", repr(FILL[76]), "FILL[77] =", repr(FILL[77]))
print("\n76 的 token 尾部:", [(i, t, ids76[i]) for i, t in enumerate(tok.convert_ids_to_tokens(ids76))][-14:])
print("\n77 的 token 尾部:", [(i, t, ids77[i]) for i, t in enumerate(tok.convert_ids_to_tokens(ids77))][-14:])
print("\n差异位置:")
for i in range(min(len(ids76), len(ids77))):
    if ids76[i] != ids77[i]:
        print(f"  首个不同 at {i}: 76→{ids76[i]} ({tok.convert_ids_to_tokens(ids76[i])!r}) "
              f"77→{ids77[i]} ({tok.convert_ids_to_tokens(ids77[i])!r})")
        break
