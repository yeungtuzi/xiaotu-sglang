import sys
sys.path.insert(0, "/h/shim")
from vllm.v1.attention.backends.mla import sparse_mla_kernels as sk
print("file =", sk.__file__, flush=True)
print("dsplit =", sk._mla_dsplit(), flush=True)
print("has_new_kernel =", hasattr(sk, "_accumulate_indexed_attention_chunk_mla576_kernel"), flush=True)
print("head_block =", sk._PREFILL_INDEXED_HEAD_BLOCK, flush=True)
