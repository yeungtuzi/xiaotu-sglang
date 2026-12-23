"""让 0.5.16 的 VocabParallelEmbedding / ParallelLMHead 接受并应用 output_dtype。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/vocab_parallel_embedding.py"
s = open(p).read()
if "output_dtype" in s:
    print("already patched")
    raise SystemExit(0)

# 1) 两个类的 __init__ 签名加参数（都以 use_presharded_weights 结尾）
old_sig = "        use_presharded_weights: bool = False,\n    ):"
new_sig = "        use_presharded_weights: bool = False,\n        output_dtype: Optional[torch.dtype] = None,\n    ):"
n_sig = s.count(old_sig)
s = s.replace(old_sig, new_sig)

# 2) 在 super().__init__() 之后记录字段
old_body = "        super().__init__()\n        self.quant_config = quant_config"
new_body = "        super().__init__()\n        self.output_dtype = output_dtype\n        self.quant_config = quant_config"
n_body = s.count(old_body)
s = s.replace(old_body, new_body)

# 3) forward 末尾应用 dtype（VocabParallelEmbedding.forward 的 return 前）
old_ret = """                output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        return output_parallel"""
new_ret = """                output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        if (
            getattr(self, "output_dtype", None) is not None
            and output_parallel.dtype != self.output_dtype
        ):
            output_parallel = output_parallel.to(self.output_dtype)
        return output_parallel"""
n_ret = s.count(old_ret)
s = s.replace(old_ret, new_ret)

open(p, "w").write(s)
import ast
ast.parse(s)
print(f"patched sig={n_sig} body={n_body} ret={n_ret}")
