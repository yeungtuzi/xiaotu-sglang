import importlib.util, os, sys
sys.path.insert(0, "/h/sgl-musa-0516/python")
mods = """sglang.srt.batch_invariant_ops
sglang.srt.batch_overlap.operations
sglang.srt.batch_overlap.operations_strategy
sglang.srt.batch_overlap.two_batch_overlap
sglang.srt.compilation.compilation_config
sglang.srt.configs.deepseek_v4
sglang.srt.distributed
sglang.srt.distributed.device_communicators.pynccl_allocator
sglang.srt.environ
sglang.srt.eplb.expert_distribution
sglang.srt.eplb.expert_location
sglang.srt.hardware_backend.npu.dsv4.dsv4_rope
sglang.srt.hardware_backend.npu.utils
sglang.srt.layers.attention.base_attn_backend
sglang.srt.layers.attention.deepseek_v4_backend
sglang.srt.layers.attention.deepseek_v4_backend_hip_radix
sglang.srt.layers.attention.dsa.dsa_topk_backend
sglang.srt.layers.attention.dsa.utils
sglang.srt.layers.attention.dsv4.compressor
sglang.srt.layers.attention.dsv4.compressor_trtllm
sglang.srt.layers.attention.dsv4.compressor_v2
sglang.srt.layers.attention.dsv4.dsv41_sparse
sglang.srt.layers.attention.dsv4.indexer
sglang.srt.layers.attention.dsv4.metadata
sglang.srt.layers.attention.dsv4.sparse_prefill_utils
sglang.srt.layers.attention.dsv4.v41_indexer
sglang.srt.layers.attention.mqa_logits_utils
sglang.srt.layers.attention.nsa.nsa_indexer
sglang.srt.layers.attention.verify_mask
sglang.srt.layers.cp.cp_decode_attn_tp
sglang.srt.layers.cp.interleave
sglang.srt.layers.cp.utils
sglang.srt.layers.deep_gemm_wrapper.configurer
sglang.srt.layers.deep_gemm_wrapper.entrypoint
sglang.srt.layers.dp_attention
sglang.srt.layers.engram
sglang.srt.layers.layer_boundary
sglang.srt.layers.layer_boundary.adapters.context_parallel
sglang.srt.layers.layernorm
sglang.srt.layers.linear
sglang.srt.layers.logits_processor
sglang.srt.layers.moe
sglang.srt.layers.moe.fused_moe_triton
sglang.srt.layers.moe.mega_moe
sglang.srt.layers.moe.mhc_post_fusion
sglang.srt.layers.moe.utils
sglang.srt.layers.quantization
sglang.srt.layers.quantization.base_config
sglang.srt.layers.quantization.fp8
sglang.srt.layers.quantization.fp8_utils
sglang.srt.layers.quantization.gguf
sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe
sglang.srt.layers.quantization.mxfp8_input
sglang.srt.layers.radix_attention
sglang.srt.layers.rotary_embedding
sglang.srt.layers.utils
sglang.srt.layers.vocab_parallel_embedding
sglang.srt.managers.mm_utils
sglang.srt.managers.schedule_batch
sglang.srt.mem_cache.deepseek_v4_compress_state
sglang.srt.mem_cache.deepseek_v4_memory_pool
sglang.srt.mem_cache.dsv41_request_window
sglang.srt.mem_cache.memory_pool
sglang.srt.model_executor.cuda_graph_config
sglang.srt.model_executor.forward_batch_info
sglang.srt.model_executor.forward_context
sglang.srt.model_executor.model_runner
sglang.srt.model_executor.runner
sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph
sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context
sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph
sglang.srt.model_executor.runner_utils.capture_mode
sglang.srt.model_loader.utils
sglang.srt.model_loader.weight_utils
sglang.srt.models.dbrx
sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc
sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8
sglang.srt.models.deepseek_common.utils
sglang.srt.models.deepseek_v2
sglang.srt.models.deepseek_v41_vit
sglang.srt.multimodal.deepseek_v41_image_processing
sglang.srt.runtime_context
sglang.srt.speculative.eagle_utils
sglang.srt.speculative.ragged_verify
sglang.srt.state_capturer.indexer_topk
sglang.srt.utils
sglang.srt.utils.custom_op
sglang.srt.utils.hf_transformers.tokenizer
sglang.srt.utils.hf_transformers_utils""".split()
root = "/h/sgl-musa-0516/python/"
missing, ok = [], []
for m in mods:
    p = m.replace(".", "/")
    if os.path.exists(root + p + ".py") or os.path.isdir(root + p):
        ok.append(m)
    else:
        missing.append(m)
print(f"存在 {len(ok)} / 缺失 {len(missing)}")
print("缺失的模块：")
for m in missing:
    print("  ", m)
