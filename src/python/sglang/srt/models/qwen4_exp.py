"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import math
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Optional, Set, Tuple, Union, NamedTuple

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.linear.utils import (
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_shard_hidden_states,
    cp_split_before_forward,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.fp8_shared_expert import (
    quantize_shared_experts_fp8_block128,
)
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.srt.layers.layer_boundary import (
    GatedResidualState,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.lm_head_quant import (
    lm_head_block_size,
    quantize_lm_head,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import post_experts_output_is_complete
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture_var,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
    _qwen3_5_is_moe,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen4_exp_ple_table import (
    PLE_FILE_PREFETCH_MIN_ROWS,
    advise_rows_willneed,
    allocate_ple_host_table,
    allocate_ple_safetensors_table,
    device_faults_pageable_pages,
    gather_ple_segments_host_to_bf16,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    linear_attn_parallel_group,
)
from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, logger
from sglang.srt.utils.common import is_musa
from torch import nn

_is_cuda = is_cuda()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


def _ple_table_is_fp6(config: Qwen4ExpTextConfig) -> bool:
    """fp6_e2m3 PLE shards: a uint8 table of packed 6-bit codes plus fp32 row
    scales, declared only by config (no quant-config route)."""
    return config.ple_embedding_dtype == "fp6_e2m3"


@eager_on_graph(True)
def _breakable_qsa_indexer(layer, hidden_states, positions, output):
    """Writes the top-k into ``output``, the caller's rows of the layer's bridge;
    allocates a new bridge when ``output`` is None."""
    # Read the live batch on every replay of this eager break.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    topk = layer._compute_qsa_topk_indices_eager(
        hidden_states=hidden_states,
        positions=positions,
        forward_batch=forward_batch,
    )
    if output is None:
        # Separate buffers cost up to buckets * max_tokens * block_topk * 4B * QSA
        # layers. For 8 buckets / 16K tokens / topk512 / 12 layers: 3 GiB -> 384 MiB
        # shared. Graphs captured on a smaller bridge keep writing and reading it.
        output = topk.new_empty((hidden_states.shape[0], topk.shape[1]))
        layer._qsa_prefill_topk_bridges.insert(0, output)
    output.fill_(0)
    output[: topk.shape[0]].copy_(topk)


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = getattr(
            forward_batch,
            "global_num_token_non_padded_cpu",
            getattr(forward_batch, "num_token_non_padded_cpu", None),  # QFNMX fb compat
        )
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens



# ---- QFNMX_CAUSAL_DUMP（实验分支 exp/causal-dump）----
# 判据：同一段 prompt 只改总长度时，前 min(T1,T2) 行的隐状态必须**逐位相同**。
# 做法：把第 1 次与第 2 次 prefill 批次的逐层隐状态**在本进程内**比对，
#       每层打印一次最大差 => 第一处非零即病灶层。不落盘、不经过 decode。
# 旧版缺陷（已在 HANDOFF §8 记录为"L24–L47 缺文件"）：文件名 `L%02d_T%d.pt`
# 不含 rank/请求号，TP=2 的两个 rank 会互相覆盖同一路径。
import os as _cos
import torch as _ct

from sglang.srt.layers.qfnmx_causal import cmp as _causal_layer  # noqa: E402


# ---- QFNMX 计时探针（env QFNMX_T=1；后台线程每 5s 打印各段平均值）----
import os as _qos
import threading as _qth
_QFNMX_T = _qos.environ.get("QFNMX_T", "0") == "1"
_QFNMX_LOCK = _qth.Lock()
_QFNMX_PEND = []
_QFNMX_TOT = {}
_QFNMX_CNT = {}
_QFNMX_STARTED = [False]


def _qt_report():
    import time as _time
    import torch
    while True:
        _time.sleep(5.0)
        with _QFNMX_LOCK:
            pend = list(_QFNMX_PEND)
            _QFNMX_PEND.clear()
        if not pend:
            continue
        try:
            torch.musa.synchronize()
        except Exception:
            pass
        agg = {}
        cnt = {}
        for _t, _s2, _e2 in pend:
            try:
                agg[_t] = agg.get(_t, 0.0) + _s2.elapsed_time(_e2)
            except Exception:
                pass
            cnt[_t] = cnt.get(_t, 0) + 1
        with _QFNMX_LOCK:
            for _t, _v in agg.items():
                _QFNMX_TOT[_t] = _QFNMX_TOT.get(_t, 0.0) + _v
                _QFNMX_CNT[_t] = _QFNMX_CNT.get(_t, 0) + cnt[_t]
        parts = " ".join(
            f"{_t}:n={cnt[_t]} avg={agg[_t]/max(cnt[_t],1):.2f}ms" for _t in agg
        )
        print(f"[QT5s] {parts}", flush=True)


def _qt_begin(tag):
    if not _QFNMX_T:
        return None
    import torch
    if not _QFNMX_STARTED[0]:
        _QFNMX_STARTED[0] = True
        _qth.Thread(target=_qt_report, daemon=True).start()
    _s = torch.musa.Event(enable_timing=True)
    _s.record()
    return (tag, _s)


def _qt_end(tok):
    if tok is None:
        return
    import torch
    _e = torch.musa.Event(enable_timing=True)
    _e.record()
    with _QFNMX_LOCK:
        _QFNMX_PEND.append((tok[0], tok[1], _e))



def _ple_skip_in_capture() -> bool:
    """捕获期跳过主机内存 gather（env SGLANG_PLE_GRAPH_SKIP=1 才启用）。"""
    import os as _os

    if _os.environ.get("SGLANG_PLE_GRAPH_SKIP", "0") != "1":
        return False
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if get_is_capture_mode():
            return True
    except Exception:
        pass
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False

class _PLEBatch(NamedTuple):  # QFNMX_PLEBATCH_NT: msgspec.Struct -> NamedTuple
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor | None
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


class _BreakablePLEBatch:
    """The live batch's PLE layout for the PLE breaks of one forward. A capture
    records this holder, and ``_breakable_prepare_ple_batch`` refills it at every
    replay."""

    def __init__(self):
        self.batch: Optional[_PLEBatch] = None


@eager_on_graph(True)
def _breakable_prepare_ple_batch(
    input_ids, *, ngram_size, ngram_eos_token_id, holder: _BreakablePLEBatch
):
    holder.batch = _prepare_ple_batch(
        input_ids=input_ids,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
        ngram_size=ngram_size,
        ngram_eos_token_id=ngram_eos_token_id,
    )


@eager_on_graph(True)
def _breakable_ple_prefetch(ple, batch):
    ple.start_prefetch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


@eager_on_graph(True)
def _breakable_ple_forward(ple, hidden_states, batch, output):
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if batch.batch is None:
        # Idle batch replayed as a dummy extend: join the collective, add nothing.
        ple.forward_idle(forward_batch)
        output.copy_(hidden_states)
        return
    # PLE pads its output to the token bucket after applying the live layout.
    torch.add(
        hidden_states,
        ple(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            batch=batch.batch,
        ),
        out=output,
    )


@eager_on_graph(True)
def _breakable_commit_ple_batch(batch):
    _commit_ple_batch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""
    # QFNMX_PLE_PREP_GUARD: 关闭 PLE 时不构造 batch
    import os as _os_pp

    if _os_pp.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        return None

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    use_decode_fast_path = (
        envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get() and mode.is_decode()
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)
    packed_query_start_loc = None

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                row_width,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, row_width, rounding_mode="floor")
        token_offsets = positions - req_indices * row_width
    elif mode.is_decode():
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        row_width = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        row_width = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        if mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            packed_query_start_loc = query_start_loc
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    if use_decode_fast_path:
        # One token per decode row: every offset is valid, no index-select needed.
        valid_tokens = torch.ones(
            processed_tokens, dtype=torch.bool, device=tokens.device
        )
    else:
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    # The forward's resolved slots: the request table may already be reused here.
    # Graph replay marks padded rows -1; the clamp sends them to dummy slot 0.
    state_indices = (
        get_attn_backend()
        .forward_state_slots(sequence_count, None)
        .working.long()
        .clamp(min=0)
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0),
                state_indices,
                torch.zeros_like(state_indices),
            )
    else:
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = torch.where(
            valid, state_indices, torch.zeros_like(state_indices)
        )

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        # Read once, before the layer loop: wait for the layer whose host
        # load-back restores the context.
        router = get_token_to_kv_pool().layer_router
        router.wait_for_part(NGRAM_PART)
        history = router.part_view(NGRAM_PART).get_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        query_start_loc=packed_query_start_loc,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    ngram = get_token_to_kv_pool().layer_router.part_view(NGRAM_PART)
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.row_width
        )
        dst_indices_raw = select_verify_intermediate_state_indices(
            None,
            forward_batch.req_pool_indices,
            batch.lengths.ne(0),
            pool.size,
        )
        ngram.set_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            ),
            dst_indices_raw,
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        ngram.set_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            ngram.set_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    ngram.set_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        ngram.set_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    if (
        forward_batch.mamba_track_indices is None
        or forward_batch.mamba_track_mask is None
    ):
        return None
    # Metadata owns physical tracking destinations in eager and graph execution.
    # The batch field is already translated in eager mode but stays virtual on
    # decode graph replay; consuming it here would mix the two address domains.
    track_indices = get_attn_backend().linear_attn_backend.state_tracking_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def _use_qwen4_varlen_prefill(
    mode: ForwardMode,
    query_start_loc: torch.Tensor | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
) -> bool:
    if (
        not envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()
        or not is_cuda()
        or mode
        not in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        )
        or query_start_loc is None
    ):
        return False
    from sglang.kernels.ops.mamba.qwen4_short_conv import (
        can_fuse_qwen4_varlen_conv,
    )

    return can_fuse_qwen4_varlen_conv(
        x,
        weight,
        state,
        state_indices,
        query_start_loc,
        req_indices,
        token_offsets,
        dilation,
    )


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


def _qfnmx_probe(tag, t):
    """QFNMX_STAGE_PROBE: 一次性数值统计。"""
    import os as _os

    if _os.environ.get("QFNMX_PROBE", "0") != "1":
        return
    try:
        f = t.float()
        print(
            f"[QFNMX_STAGE] {tag} mean={f.mean().item():.3e} std={f.std().item():.3e} "
            f"absmax={f.abs().max().item():.3e} nan={int(f.isnan().sum())}",
            flush=True,
        )
    except Exception as e:  # pragma: no cover
        print(f"[QFNMX_STAGE] {tag} probe failed: {e}", flush=True)


_QFNMX_T_ACC = {}  # QFNMX_TIME_ACC2


def _qfnmx_t_add(key, dt):
    """QFNMX_TIME_ACC2: 通用分段计时，每 48 次打印一次当前窗口。"""
    import os as _os

    if _os.environ.get("QFNMX_TIME", "0") != "1":
        return
    _QFNMX_T_ACC[key] = _QFNMX_T_ACC.get(key, 0.0) + dt
    _QFNMX_T_ACC["n"] = _QFNMX_T_ACC.get("n", 0) + 1
    if _QFNMX_T_ACC["n"] % 48 == 0:
        items = " ".join(
            "%s=%.1fms" % (k, v * 1e3) for k, v in _QFNMX_T_ACC.items() if k != "n"
        )
        print("[QFNMX_TIME] layers=%d %s" % (_QFNMX_T_ACC["n"], items), flush=True)
        for k in list(_QFNMX_T_ACC):
            if k != "n":
                _QFNMX_T_ACC[k] = 0.0


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        # QFNMX_PLE_OFFLOAD_ENV: 环境变量打开 PLE 词表 host-offload（省显存）
        import os as _os_off

        offload_embedding = bool(config.ple_offload_embedding) or (
            _os_off.environ.get("QFNMX_PLE_OFFLOAD", "0") == "1"
        )
        if _ple_table_is_fp6(config) and not offload_embedding:
            raise ValueError(
                'ple_embedding_dtype="fp6_e2m3" packs rows into uint8; it '
                "requires ple_offload_embedding so the Triton gather unpacks "
                "them"
            )
        # Offload only needs this embedding's metadata: build it on meta so the
        # shard is never allocated on the device.
        with torch.device("meta") if offload_embedding else nullcontext():
            ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.uint8
                    if _ple_table_is_fp6(config)
                    else torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
            )
        # weight_scale stays a real device tensor.
        ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )
        if offload_embedding:
            backend = getattr(config, "ple_offload_backend", None)
            if not backend or backend == "auto":
                if is_musa():
                    from sglang.srt.hardware_backend.musa.musa_arch import (
                        get_musa_arch_profile,
                    )

                    backend = get_musa_arch_profile().default_ple_offload_backend
                else:
                    backend = "pinned"
            table_dir = getattr(config, "ple_offload_dir", None) or os.environ.get(
                "XIAOTU_PLE_DIR"
            )
            ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                ngram_embedding,
                backend=backend,
                table_dir=table_dir,
                # checkpoint shard i holds global rows [i*S, (i+1)*S) with
                # S = ceil(org_vocab / split_ngram_parts) -- the same formula
                # the loader uses to place shard tensors; the safetensors
                # backend maps those tensors in place and needs the layout.
                safetensors_shard_size=(
                    (
                        ngram_embedding.org_vocab_size
                        + int(getattr(config, "split_ngram_parts", 512))
                        - 1
                    )
                    // int(getattr(config, "split_ngram_parts", 512))
                    if backend == "safetensors"
                    else None
                ),
                safetensors_key_prefix=ngram_prefix if backend == "safetensors" else None,
            )
        self.ngram_embedding = ngram_embedding

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion and decode_sized:
            from sglang.kernels.ops.embeddings.qwen4_ngram import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        try:  # QFNMX_PLE_IDS
            import os as _oi

            if _oi.environ.get("QFNMX_PLE_IDS", "0") == "1":
                _g = ngram_ids.float()
                _e = embeddings.float()
                print(f"[PLE_IDS] ngram_ids shape={tuple(ngram_ids.shape)} "
                      f"dtype={ngram_ids.dtype} min={int(_g.min())} max={int(_g.max())} "
                      f"mean={float(_g.mean()):.1f} zeros={float((_g == 0).float().mean()):.3f} "
                      f"| emb shape={tuple(_e.shape)} absmax={float(_e.abs().max()):.4f} "
                      f"mean={float(_e.mean()):.5f}", flush=True)
        except Exception as _ei:
            print(f"[PLE_IDS] fail {_ei}", flush=True)
        try:  # QFNMX_PLE_DUMP
            import json as _j
            import os as _o

            if (_o.environ.get("QFNMX_PLE_DUMP", "0") == "1"
                    and "EXTEND" in str(forward_batch.forward_mode)
                    and embeddings.shape[0] > 1):
                _e = embeddings.float().reshape(embeddings.shape[0], -1)
                _sig = [round(float(v), 5) for v in _e[:80].sum(dim=-1).tolist()]
                with open("/home/mccuseradmin/s5000/probe/ple_dump.jsonl", "a") as _f:
                    _f.write(_j.dumps({"rows": int(_e.shape[0]),
                                       "mode": str(forward_batch.forward_mode),
                                       "rowsum": _sig}) + "\n")
        except Exception as _ex:
            print(f"[QFNMX_PLE_DUMP] failed {_ex}", flush=True)
        try:  # QFNMX_PLE_SCALE
            import os as _ossc

            _sc = float(_ossc.environ.get("QFNMX_PLE_SCALE", "1"))
            if _sc != 1.0:
                embeddings = embeddings * _sc
        except Exception:
            pass
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    row_scale_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim: tl.constexpr,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    is_fp6: tl.constexpr,
    BLOCK_D: tl.constexpr,
    seg_bases=0,
    seg_starts=0,
    seg_ends=0,
    SEG_COUNT: tl.constexpr = 0,
    SEG_BLOCK: tl.constexpr = 1,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    if SEG_COUNT > 0:
        # Checkpoint-backed table: the rows are split across read-only mmaps
        # (one per safetensors shard), so the row's segment base replaces the
        # single weight pointer and the row offset restarts per segment. One
        # launch still; the segment is a <=7-step lookup in an L1-hot array.
        seg_ids = tl.arange(0, SEG_BLOCK)
        starts = tl.load(seg_starts + seg_ids, mask=seg_ids < SEG_COUNT, other=2**62)
        seg = tl.maximum(tl.sum((starts <= local_idx).to(tl.int32)) - 1, 0)
        bound = tl.load(seg_starts + seg)
        row_valid = (
            in_range & (local_idx >= bound) & (local_idx < tl.load(seg_ends + seg))
        )
        base = tl.load(seg_bases + seg)
        row_off = local_idx - bound
    else:
        row_valid = in_range
        base = weight_ptr
        row_off = local_idx
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp6:
        # Packed e2m3: 4 codes per 3-byte little-endian group (high 6 bits of
        # byte 2 are the 4th code). The e2m3 magnitude grid is three step
        # blocks: codes 0..15 step 0.125, 16..23 step 0.25 from 2, 24..31 step
        # 0.5 from 4; bit 5 is the sign. One float32 scale per row.
        weight_ptr = base.to(tl.int64).to(tl.pointer_type(tl.uint8))
        scale_ptr = row_scale_ptr.to(tl.int64).to(tl.pointer_type(tl.float32))
        row_bytes = row_off * ((embedding_dim // 4) * 3)
        group = offsets // 4
        lane = offsets % 4
        b0 = tl.load(weight_ptr + row_bytes + group * 3, mask=mask, other=0).to(
            tl.uint32
        )
        b1 = tl.load(weight_ptr + row_bytes + group * 3 + 1, mask=mask, other=0).to(
            tl.uint32
        )
        b2 = tl.load(weight_ptr + row_bytes + group * 3 + 2, mask=mask, other=0).to(
            tl.uint32
        )
        codes = ((b0 | (b1 << 8) | (b2 << 16)) >> (lane * 6)) & 63
        magnitude = codes.to(tl.int32) & 31
        value = tl.where(
            magnitude < 16,
            magnitude.to(tl.float32) * 0.125,
            tl.where(
                magnitude < 24,
                2.0 + (magnitude - 16).to(tl.float32) * 0.25,
                4.0 + (magnitude - 24).to(tl.float32) * 0.5,
            ),
        )
        value = tl.where((codes & 32) != 0, -value, value)
        # One float32 scale per row (per-row 160-block quantization).
        value = value * tl.load(scale_ptr + local_idx)
        values = value
    else:
        if is_fp8:
            weight_ptr = base.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
        else:
            weight_ptr = base.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        values = tl.load(
            weight_ptr + row_off * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(row_valid, values, 0.0).to(tl.bfloat16),
        mask=mask,
    )


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from host memory (pinned, or a file-backed mmap).

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, packed fp6 e2m3 with fp32 row scales in
    a uint8 container, bf16 otherwise); gathers emit bf16.

    The source weight may be on the meta device; only its metadata is used.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
        safetensors_shard_size: Optional[int] = None,
        safetensors_key_prefix: Optional[str] = None,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise TypeError(
                "PLE embedding offload requires bfloat16, fp8, or packed fp6 "
                f"weights, got {embedding.weight.dtype}"
            )
        # A uint8 container is the packed fp6 e2m3 table: rows hold
        # embedding_dim//4*3 bytes (4 codes per 3 bytes) and one float32 scale
        # covers each whole row of embedding_dim values.
        self._is_fp6 = embedding.weight.dtype == torch.uint8
        if self._is_fp6 and embedding.embedding_dim % 32:
            raise ValueError(
                "packed fp6 PLE rows pack 4 codes per 3 bytes and carry one "
                "scale per row: embedding_dim "
                f"{embedding.embedding_dim} must be a multiple of 32"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        # A uint8 table stores packed bytes, not logical elements: each row
        # holds embedding_dim//4*3 bytes (4 codes per 3 bytes).
        table_shape = source_weight.shape
        if self._is_fp6:
            table_shape = (
                table_shape[0],
                self.embedding_dim // 4 * 3,
            )
        self._segments = None
        if backend == "safetensors":
            # Map the checkpoint's own shard tensors read-only; the gather
            # walks a per-segment base table instead of one host pointer, so
            # no tensor of the table's size is ever materialized.
            self._segments = allocate_ple_safetensors_table(
                model_dir=table_dir,
                prefix=safetensors_key_prefix,
                dtype=source_weight.dtype,
                # uint8/fp8 rows are one byte per element already; bf16 rows
                # are two. (table_shape is the *packed* shape for fp6.)
                row_bytes=int(table_shape[-1]) * source_weight.element_size(),
                shard_size=safetensors_shard_size,
                vocab_start=self.shard_indices.org_vocab_start_index,
                vocab_end=self.shard_indices.org_vocab_end_index,
            )
            host_table = torch.empty(0, dtype=source_weight.dtype)
            host_table._sglang_ple_segments = self._segments
        else:
            host_table = allocate_ple_host_table(
                shape=table_shape,
                dtype=source_weight.dtype,
                backend=backend,
                table_dir=table_dir,
                # Each TP rank holds a different vocabulary shard of the same shape.
                tag=(
                    f"rows{self.shard_indices.org_vocab_start_index}"
                    f"-{self.shard_indices.org_vocab_end_index}"
                ),
            )
        # Only the file backend has anything to prefetch (rows live on storage).
        self._file_prefetcher = make_ple_file_prefetcher(host_table)
        # ... and only there does a prefill-sized gather read its rows on the host, on a
        # GPU that faults each row's page through the driver (see _gathers_on_host).
        table_path = getattr(host_table, "_sglang_ple_file_path", None)
        self._stages_on_host = (
            table_path is not None
            and torch.cuda.is_available()
            and device_faults_pageable_pages(torch.cuda.current_device())
        )
        # The host copy advises its rows' pages through this descriptor first.
        self._table_fd = (
            os.open(table_path, os.O_RDONLY) if self._stages_on_host else None
        )
        # ... and only it needs its resident set bounded: a fault maps a whole
        # folio, so the mapping would otherwise creep towards the full table.
        self._file_rss_trimmer = make_ple_file_rss_trimmer(
            host_table, self._file_prefetcher
        )
        self._musa_host_segments = False
        self._musa_zc_buf = None
        if self._segments is not None and is_musa():
            from sglang.srt.hardware_backend.musa.musa_arch import (
                get_musa_arch_profile,
            )

            self._musa_host_segments = bool(
                get_musa_arch_profile().ple_requires_host_staging
            )
        cpu_weight = nn.Parameter(host_table, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        # fp6 tables also carry one fp32 scale per row. Small, like
        # weight_scale, so it lives on the device and the gather kernel
        # indexes it by local row.
        self.register_buffer(
            "row_scales",
            (
                torch.zeros(
                    (self.num_embeddings_per_partition, 1),
                    dtype=torch.float32,
                    device=embedding.weight_scale.device,
                )
                if self._is_fp6
                else None
            ),
            persistent=True,
        )
        # One (starts, ends, bases, block) set per table, built on first use
        # and cached: constant across gathers, so CUDA-graph capture never
        # allocates and the host addresses are fixed at mapping time.
        self._seg_tensors = None
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)

    def _get_musa_zc_buf(self, nbytes: int):
        if nbytes <= 0:
            return None
        from sglang.srt.hardware_backend.musa.musa_arch import (
            MusaZeroCopyBuffer,
            get_musa_arch_profile,
        )

        prof = get_musa_arch_profile()
        if not prof.can_map_host_memory:
            return None
        if self._musa_zc_buf is not None and self._musa_zc_buf.nbytes >= nbytes:
            return self._musa_zc_buf
        alloc_bytes = max(int(nbytes), 2 * 1024 * 1024)
        old_buf = self._musa_zc_buf
        self._musa_zc_buf = None
        if old_buf is not None:
            old_buf.close()
        try:
            dev_idx = (
                int(self.weight_scale.device.index or 0)
                if hasattr(self, "weight_scale") and self.weight_scale.device.type == "musa"
                else 0
            )
            self._musa_zc_buf = MusaZeroCopyBuffer(alloc_bytes, device_index=dev_idx)
        except Exception as exc:
            logger.warning(
                "MUSA PLE zero-copy buffer alloc failed (%s); falling back to H2D",
                exc,
            )
            self._musa_zc_buf = None
        return self._musa_zc_buf

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        # QFNMX_PLE_TIME: 统计 PLE gather 的墙钟耗时
        import os as _os_plt
        import time as _tm_plt

        _qfnmx_t0 = _tm_plt.perf_counter() if _os_plt.environ.get("QFNMX_PLE_TIME") == "1" else 0.0
        # 【2026-11-18】图捕获期跳过 PLE gather：本内核按设计零拷贝读取主机 pinned 表，
        # MUSA 在 graph capture 中会非法访问。捕获时只记录输出缓冲（形状固定），
        # 真实数据由每步的 eager 预取（图外）填入。
        if _ple_skip_in_capture():
            if _qfnmx_t0:
                print(
                    f"[QFNMX_PLE_TIME] skip_in_capture {( _tm_plt.perf_counter()-_qfnmx_t0)*1e3:.2f}ms",
                    flush=True,
                )
            return output
        # QFNMX_PLE_HOST_GATHER: 表在 pinned 主机内存时，用 UVA gather（MUSA 上原内核非法访存）
        if (
            flat_ids.numel()
            and self.weight.device.type == "cpu"
            and self._segments is None
            and __import__("os").environ.get("QFNMX_PLE_HOST_GATHER", "1") == "1"
        ):
            from sglang.srt.layers.quantization.host_gather import (
                host_embedding_gather,
            )

            _vs = self.shard_indices.org_vocab_start_index
            _ve = self.shard_indices.org_vocab_end_index
            _ok = (flat_ids >= _vs) & (flat_ids < _ve)
            _local = (flat_ids - _vs).clamp_(0, self.weight.shape[0] - 1)
            _sc = getattr(self, "row_scales", None)
            if _sc is not None and _sc.device.type != "cpu":
                _sc = None
            _emb = host_embedding_gather(self.weight, _local, _sc)
            _emb = torch.where(_ok.unsqueeze(-1), _emb, torch.zeros_like(_emb))
            output.copy_(_emb.view(expected_shape))
            return output
        if flat_ids.numel():
            if self._musa_host_segments:
                vocab_start = self.shard_indices.org_vocab_start_index
                vocab_end = self.shard_indices.org_vocab_end_index
                need_bytes = int(flat_ids.numel()) * self.embedding_dim * 2
                zc_buf = self._get_musa_zc_buf(need_bytes)
                gather_ple_segments_host_to_bf16(
                    segments=self._segments,
                    flat_ids=flat_ids,
                    vocab_start=vocab_start,
                    vocab_end=vocab_end,
                    is_fp8=(self.weight.dtype == torch.float8_e4m3fn),
                    weight_scale=None,
                    device=output.device,
                    zc_buf=zc_buf,
                    out=output,
                )
                return output
            table, ids = self.weight, flat_ids
            vocab_start = self.shard_indices.org_vocab_start_index
            vocab_end = self.shard_indices.org_vocab_end_index
            if self._gathers_on_host(flat_ids):
                table, ids = self._stage_rows(flat_ids, vocab_start, vocab_end)
                vocab_start, vocab_end = 0, table.shape[0]
            elif self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids, vocab_start=vocab_start, vocab_end=vocab_end
                )
            if self._segments is not None:
                if self._seg_tensors is None:
                    self._seg_tensors = self._segments.indirection_tensors(
                        input_ids.device
                    )
                seg_starts, seg_ends, seg_bases, seg_block = self._seg_tensors
                seg_count = len(self._segments.segments)
            else:
                seg_starts = seg_ends = seg_bases = 0
                seg_block, seg_count = 1, 0
            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                0 if self._seg_tensors is not None else table.data_ptr(),
                self.row_scales.data_ptr() if self._is_fp6 else 0,
                ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=vocab_start,
                tp_vocab_end=vocab_end,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                is_fp6=self._is_fp6,
                BLOCK_D=self._block_d,
                seg_bases=seg_bases,
                seg_starts=seg_starts,
                seg_ends=seg_ends,
                SEG_COUNT=seg_count,
                SEG_BLOCK=seg_block,
            )
        return output

    def _gathers_on_host(self, flat_ids: torch.Tensor) -> bool:
        """A prefill-sized gather from the file-backed table reads its rows on the host when
        the GPU faults pageable pages through the driver (HMM): from the kernel, every row
        whose page the GPU has not mapped is a fault served one at a time, ~0.5 ms per page,
        seconds per prefill chunk. A GPU that reads through the host's page tables (GB10),
        decode-sized gathers and captured ones stay in the kernel."""
        return (
            self._stages_on_host
            and flat_ids.is_cuda
            and flat_ids.numel() >= PLE_FILE_PREFETCH_MIN_ROWS
            and not torch.cuda.is_current_stream_capturing()
        )

    def _stage_rows(self, flat_ids: torch.Tensor, vocab_start: int, vocab_end: int):
        """This rank's distinct rows of ``flat_ids``, read from the table on the host into
        pinned memory and copied to the device in one transfer, and the ids remapped into
        them (-1 outside the shard). The kernel then converts the staged rows exactly as it
        converts the table's."""
        ids = flat_ids.cpu()  # a prefill chunk's ids: one sync, as the page hint takes
        in_range = (ids >= vocab_start) & (ids < vocab_end)
        rows, inverse = torch.unique(ids[in_range] - vocab_start, return_inverse=True)
        if rows.numel() == 0:
            # The kernel reads row 0 for an id outside the shard before zeroing it.
            rows = torch.zeros(1, dtype=torch.int64)
        # [rows, row bytes], whatever the dtype.
        table = self.weight.data.view(torch.uint8)
        # The copy below runs on one thread: queue every cold row's read first.
        advise_rows_willneed(self._table_fd, rows, table.shape[1])
        staged = torch.empty(
            (rows.numel(), table.shape[1]), dtype=torch.uint8, pin_memory=True
        )
        torch.index_select(table, 0, rows, out=staged)
        local = torch.full(ids.shape, -1, dtype=torch.int64)
        local[in_range] = inverse
        device = flat_ids.device
        staged = staged.to(device, non_blocking=True).view(self.weight.dtype)
        return staged, local.pin_memory().to(device, non_blocking=True)

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.get_device_module().Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        short_conv = get_token_to_kv_pool().layer_router.read(
            self.layer_id, SHORT_CONV_PART
        )
        conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)

        import os as _os_gdn
        if _os_gdn.environ.get("QFNMX_GDN_DBG") == "1" and not globals().get("_qfnmx_gdn_dbg"):
            globals()["_qfnmx_gdn_dbg"] = True
            print(
                "[QFNMX_GDN_DBG] "
                f"x={tuple(x.shape)}:{x.dtype} "
                f"conv_state={tuple(conv_state.shape)}:{conv_state.dtype} "
                f"w={tuple(self.conv1d.weight.shape)}:{self.conv1d.weight.dtype} "
                f"dil={self.short_conv_dilation} state_len={self.short_conv_state_len} "
                f"idx={batch.state_indices.dtype} row_width={batch.row_width} "
                f"fast={batch.use_decode_fast_path} mode={batch.mode}",
                flush=True,
            )
        # QFNMX_GDN_CONV=1：decode（T<=8、bf16、state_len=9、dilation=3）走自研融合 kernel
        import os as _os_gc
        if (
            _os_gc.environ.get("QFNMX_GDN_CONV", "0") == "1"
            and 0 < x.shape[0] <= 8
            and x.dtype is torch.bfloat16
            and conv_state.dtype is torch.bfloat16
            and self.conv1d.weight.dtype is torch.bfloat16
            and batch.state_indices.dtype is torch.int64
            and self.conv_kernel_size == 4
            and not torch.compiler.is_compiling()
        ):
            _g = _qfnmx_gdn_conv(
                x, self.conv1d.weight, conv_state, batch.state_indices,
                int(self.short_conv_state_len or conv_state.shape[-1]), 4,
                int(self.short_conv_dilation),
            )
            if _g is not None:
                return _g
        if _use_qwen4_varlen_prefill(
            batch.mode,
            batch.query_start_loc,
            x,
            self.conv1d.weight,
            conv_state,
            batch.state_indices,
            batch.req_indices,
            batch.token_offsets,
            self.short_conv_dilation,
        ):
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                fused_qwen4_varlen_conv,
            )

            track = _ple_track_targets(forward_batch, batch)
            track_indices, track_offsets = track if track is not None else (None, None)
            conv_output = fused_qwen4_varlen_conv(
                x,
                self.conv1d.weight,
                conv_state,
                batch.state_indices,
                batch.query_start_loc,
                batch.req_indices,
                batch.token_offsets,
                self.short_conv_dilation,
                track_indices=track_indices,
                track_offsets=track_offsets,
            )
            return F.silu(conv_output)

        if batch.use_decode_fast_path:
            # With row_width=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.row_width, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.row_width + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.row_width, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_state = intermediate_state.to(
                    dtype=intermediate_cache.dtype
                )
                dst_indices_raw = select_verify_intermediate_state_indices(
                    None,
                    forward_batch.req_pool_indices,
                    batch.lengths.ne(0),
                    get_req_to_token_pool().size,
                )
                if dst_indices_raw is None:
                    intermediate_cache[
                        : batch.lengths.shape[0], : batch.row_width
                    ].copy_(intermediate_state)
                else:
                    intermediate_cache[
                        dst_indices_raw.to(dtype=torch.long), : batch.row_width
                    ] = intermediate_state
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        # Breakable replays keep capture mode on but prefetch inside an eager
        # break with live token counts, so only real capture uses graph buffers.
        if get_is_capture_mode() and not is_in_breakable_cuda_graph():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.get_device_module().current_stream())
        lookup_ids.record_stream(stream)
        with torch.get_device_module().stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.get_device_module().current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        sp_active = layernorm_sp.runs_sp(_get_ple_forward_mode(forward_batch))
        hidden_rows = hidden_states.shape[0] if sp_active else batch.processed_tokens
        hidden_states = hidden_states[:hidden_rows]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            embeddings = self.ple_embedding(batch, forward_batch)
        if sp_active:
            embeddings = _pad_token_rows(embeddings, batch.physical_tokens)
            embeddings = layernorm_sp.shard_token_rows(
                embeddings, group=get_parallel().tp_group
            )
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        from sglang.kernels.ops.elementwise.qwen4_gate import (
            can_fuse_qwen4_gate_reduce,
            fused_qwen4_gate_reduce,
        )

        fused_gate_reduce = (
            self.ple_embedding.enable_ple_fusion
            and batch.mode.is_target_verify()
            and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value)
        )
        if fused_gate_reduce:
            gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
        else:
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            gate = gate / math.sqrt(hidden_size)
            fused_gate_value = False
            if batch.use_decode_fast_path:
                from sglang.kernels.ops.elementwise.qwen4_gate import (
                    can_fuse_qwen4_gate_value,
                    fused_qwen4_gate_value,
                )

                fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
            if fused_gate_value:
                gated_value = fused_qwen4_gate_value(gate, value)
            else:
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = torch.sigmoid(gate)
                gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        if self.ple_embedding.enable_ple_fusion and batch.mode.is_target_verify():
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_verify_conv,
                fused_qwen4_verify_conv,
            )

            short_conv = get_token_to_kv_pool().layer_router.read(
                self.layer_id, SHORT_CONV_PART
            )
            conv_args = (
                gated_value_normed,
                gated_value,
                self.conv1d.weight,
                short_conv.view.layer_cache(short_conv.view_layer_id),
                batch.state_indices,
                batch.valid_tokens,
                batch.row_width,
                self.short_conv_dilation,
                short_conv.view.layer_intermediate_cache(short_conv.view_layer_id),
            )
            if can_fuse_qwen4_verify_conv(*conv_args):
                output = fused_qwen4_verify_conv(*conv_args)
                return _pad_token_rows(output, batch.physical_tokens)
        if sp_active:
            full_conv_input = layernorm_sp.all_gather_token_rows(
                gated_value_normed,
                total_rows=batch.processed_tokens,
                group=get_parallel().tp_group,
            )
            conv_output = self._short_conv(full_conv_input, forward_batch, batch)
            conv_output = layernorm_sp.shard_token_rows(
                _pad_token_rows(conv_output, batch.physical_tokens),
                group=get_parallel().tp_group,
            )
            output = gated_value + conv_output
            if not batch.use_decode_fast_path:
                valid_tokens = layernorm_sp.shard_token_rows(
                    _pad_token_rows(
                        batch.valid_tokens.unsqueeze(-1), batch.physical_tokens
                    ),
                    group=get_parallel().tp_group,
                )
                output = torch.where(
                    valid_tokens,
                    output,
                    torch.zeros_like(output),
                )
            return output
        conv_output = self._short_conv(gated_value_normed, forward_batch, batch)
        output = gated_value + conv_output
        if not batch.use_decode_fast_path:
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        return _pad_token_rows(output, batch.physical_tokens)


class _MixStreams:
    """The layer stack's terminal read: the gated mix down to one stream. The
    stack ends on the mix, with no final norm after it."""

    def __init__(self, hyper_connection_mixer, normalized_input=None):
        self.hyper_connection_mixer = hyper_connection_mixer
        self.normalized_input = normalized_input

    def __call__(self, hidden_states):
        return self.hyper_connection_mixer.mix(
            hidden_states, normalized_input=self.normalized_input
        )[0]


@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP."""

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    ffn_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None


_QFNMX_PLE_WARNED = [False]


def _has_ple(layer_id, config) -> bool:
    import os as _os

    if _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        if not _QFNMX_PLE_WARNED[0]:
            _QFNMX_PLE_WARNED[0] = True
            print(
                "[QFNMX] PLE 已禁用（0.5.16 的 GDN 后端无 state-slot API）—— 输出会与参考不同",
                flush=True,
            )
        return False
    return _has_ple_impl(layer_id, config)


def _has_ple_impl(layer_id, config) -> bool:
    """QFNMX_PLE_LAYER_OFF: 环境变量关闭时，层构造阶段就不建 PLE。"""
    import os as _os_pl

    if _os_pl.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        return False
    return (layer_id + 1) in config.ple_layer_ids


def _shards_rows_over_cp(forward_batch: ForwardBatch) -> bool:
    """A CP extend under CP-TP group sharing: every layer runs on this rank's
    zigzag token rows, and the GDN and the PLE gather the sequence in global
    token order where they need it. The batch metadata stays global."""
    return (
        get_parallel().enable_cp_tp_group_sharing
        and forward_batch.attn_cp_metadata is not None
        and is_cp_active(forward_batch)
    )


def _linear_attn_options():
    """Linear attention scans the sequence in token order, and its output owes
    the sum over the group its heads are partitioned over."""
    return dict(
        tp_group=(
            SumGroup.TP if linear_attn_parallel_group() == "tp" else SumGroup.ATTN_TP
        ),
        in_token_order=True,
    )


def _qwen4_exp_stage_facts(config, layer_id, *, residual=None, linear_attention=False):
    """The attention and FFN stages a gated hyper-connection layer of either
    kind declares: the model's shared declaration function (see make_layers),
    which the layer declares itself with. ``residual`` is the layer's own
    reads and updates of the streams; without it, the stages declare what
    those do. A PLE layer's attention read needs every row, for the PLE
    embedding is computed for all of them. ``linear_attention`` for a GDN
    layer."""
    if residual is None:
        residual = GatedResidualState.facts(
            attn_reads_every_row=_has_ple(layer_id, config)
        )
    sparse = _qwen3_5_is_moe(config)
    return (
        declare_attn(
            read=residual.attn_readout,
            update=residual.attn_update,
            **(_linear_attn_options() if linear_attention else {}),
        ),
        declare_ffn(
            sparse=sparse,
            next_layer_sparse=sparse,
            read=residual.ffn_readout,
            update=residual.ffn_update,
        ),
    )


def _build_qwen4_exp_stages(config, layer_id, residual, *, linear_attention=False):
    """The attention and FFN stage boundaries of one gated hyper-connection
    layer, declared by _qwen4_exp_stage_facts with the layer's own reads and
    updates (``residual``).

    Each read normalizes the streams itself, so neither stage binds a norm, and
    the writes are gated injections, so neither stage offers a fused
    add-and-norm candidate.
    """
    attn, ffn = _qwen4_exp_stage_facts(
        config, layer_id, residual=residual, linear_attention=linear_attention
    )
    return append_stages((attn, None), (ffn, None))


def _prepare_decode_moe_comm(mlp):
    # qwen4_decode pulls in CUDA-only communication kernels (tvm_ffi), so
    # only import it where its Blackwell decode path can be enabled.
    if not (_is_cuda and isinstance(mlp, Qwen2MoeSparseMoeBlock)):
        return None
    from sglang.srt.layers.moe.qwen4_decode import prepare_qwen4_decode_comm

    return prepare_qwen4_decode_comm(mlp)


def _sp_moe_keeps_local_rows() -> bool:
    a2a = get_moe_a2a_backend()
    return a2a.is_deepep() or a2a.is_megamoe()


# ==================== QFNMX_GDN_CONV：short-conv 融合 ====================
_QFNMX_GDN = {"lib": None, "buf": {}, "bad": False}


def _qfnmx_gdn_conv(x, w, conv_state, idx, L, KD, dil):
    import ctypes
    import os

    import torch

    st = _QFNMX_GDN
    if st["bad"] or os.environ.get("QFNMX_GDN_CONV", "0") != "1":
        return None
    try:
        if st["lib"] is None:
            from sglang.srt.hardware_backend.musa.musa_arch import resolve_musa_so

            so_path = resolve_musa_so("libqfnmx_gdn_conv.so")
            if not so_path:
                st["bad"] = True
                return None
            lib = ctypes.CDLL(so_path)
            U, I32 = ctypes.c_uint64, ctypes.c_int32
            lib.qfnmx_gdn_conv_run.restype = ctypes.c_int
            lib.qfnmx_gdn_conv_run.argtypes = [U, U, U, U, U, U, I32, I32, I32, I32, I32]
            st["lib"] = lib
        T, C = int(x.shape[0]), int(x.shape[1])
        key = (x.device, T, C)
        buf = st["buf"].get(key)
        if buf is None:
            buf = torch.empty((T, C), dtype=torch.bfloat16, device=x.device)
            st["buf"][key] = buf
        rc = st["lib"].qfnmx_gdn_conv_run(
            torch.musa.current_stream().musa_stream,
            x.data_ptr(), w.data_ptr(), conv_state.data_ptr(), idx.data_ptr(),
            buf.data_ptr(), T, C, L, KD, dil,
        )
        if rc != 0:
            st["bad"] = True
            return None
        return buf
    except Exception as e:
        st["bad"] = True
        print(f"[QFNMX_GDN_CONV] fallback: {e}", flush=True)
        return None


class Qwen4ExpLayerExtensionMixin:
    stage_facts = staticmethod(_qwen4_exp_stage_facts)

    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        linear_attention: bool = False,
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None

        # The gated reads normalize the streams themselves, so these layers
        # have neither of the norms their base class builds.
        for attr_name in ("input_layernorm", "post_attention_layernorm"):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if _has_ple(layer_id, config):
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.attn_boundary, self.ffn_boundary = _build_qwen4_exp_stages(
            config,
            layer_id,
            GatedResidualState(
                expand=self._widen_streams,
                attn_mix=self._attn_mix,
                ffn_mix=self._ffn_mix,
                attn_combine=self._attn_combine,
                ffn_combine=self._ffn_combine,
                # The PLE embedding is computed for every row.
                attn_reads_every_row=_has_ple(layer_id, config),
            ).residual_ops(),
            linear_attention=linear_attention,
        )

        self._decode_moe_comm = _prepare_decode_moe_comm(self.mlp)

    @contextmanager
    def hc_norms(self, normalized_input, next_norm):
        norms = _HCNorms(normalized_input, next_norm)
        # A prepared norm can only follow its residual without row movement.
        self._hc_norms = (
            norms
            if get_parallel().attn_dp_size == 1
            and get_parallel().attn_cp_size == 1
            and get_parallel().moe_ep_size == 1
            and not get_attn_tp_context().input_scattered
            and get_moe_a2a_backend().is_none()
            else None
        )
        try:
            yield norms
        finally:
            self._hc_norms = None

    def _widen_streams(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Open the layer stack's input into one stream per hyper connection.
        An MTP draft is handed streams that are already widened."""
        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] == hc_dim:
            return hidden_states
        assert hidden_states.shape[-1] == self.hidden_size
        return torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)

    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        normalized_input = (
            self._hc_norms.attn_input
            if self._hc_norms is not None and self.ple is None
            else None
        )
        return self.attn_hyper_connection.mix(
            residual, normalized_input=normalized_input
        )

    def _attn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.ffn_input = (
            self.attn_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self.mlp_hyper_connection.hc_norm
            )
        )
        return hidden_states

    def _ffn_mix(self, residual):
        normalized_input = (
            self._hc_norms.ffn_input if self._hc_norms is not None else None
        )
        return self.mlp_hyper_connection.mix(
            residual, normalized_input=normalized_input
        )

    def _ffn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.output = (
            self.mlp_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self._hc_norms.next_norm
            )
        )
        return hidden_states

    def _add_ple_embedding(self, residual: torch.Tensor) -> torch.Tensor:
        forward_batch, ple_batch = self._ple_forward_batch, self._ple_batch
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            output = torch.empty_like(residual)
            _breakable_ple_forward(
                ple=self.ple, hidden_states=residual, batch=ple_batch, output=output
            )
            return output
        if ple_batch is None:
            if not _get_ple_forward_mode(forward_batch).is_idle():
                raise RuntimeError("non-idle Qwen4 PLE forward is missing its batch")
            self.ple.forward_idle(forward_batch)
            return residual
        if _shards_rows_over_cp(forward_batch):
            # The n-gram window and the short conv read the sequence in global
            # token order: run on the gathered rows, keep this rank's rows.
            full_rows = cp_gather_after_forward(residual, forward_batch)
            embedding = self.ple(full_rows, forward_batch, ple_batch)
            return residual + cp_shard_hidden_states(embedding, forward_batch)
        return residual + self.ple(residual, forward_batch, ple_batch)

    def _prepare_attn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],
    ) -> torch.Tensor:
        # The read runs inside prepare and reaches the PLE batch through the
        # layer for the duration of that call.
        if self.ple is None:
            return self.attn_boundary.prepare(hidden_states, forward_batch)
        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch
        try:
            return self.attn_boundary.prepare(hidden_states, forward_batch)
        finally:
            self._ple_forward_batch = self._ple_batch = None

    def _run_ffn_stage(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段
            _causal_layer(1002 + 10 * self.layer_id, hidden_states)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段
            _causal_layer(1004 + 10 * self.layer_id, hidden_states)
        if (
            self._decode_moe_comm is not None
            and hidden_states.shape[0] == 1
            and hidden_states.dtype == torch.bfloat16
            and not get_attn_tp_context().input_scattered
            and not torch.compiler.is_compiling()
        ):
            from sglang.srt.layers.moe.qwen4_decode import qwen4_decode_moe

            # QFNMX_SKIP_DECODE_MOE=1：诊断用，跳过 MoE 计算（输出错，只测时间）
            import os as _os_skip
            if _os_skip.environ.get("QFNMX_SKIP_DECODE_MOE", "0") == "1":
                hidden_states = torch.zeros_like(hidden_states)
            else:
                hidden_states = qwen4_decode_moe(
                    hidden_states, self.mlp, self._decode_moe_comm
                )
            return self.ffn_boundary.complete_now(
                hidden_states, forward_batch, already_reduced=True
            )
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3, 10, 47):  # QFNMX_STAGE_MULTI
            _qfnmx_probe("%s_l0_ffn_in_L0" % getattr(self, "layer_id", -1), hidden_states)
        try:  # QFNMX_MOE_DUMP2
            import os as _omd2

            if (
                _omd2.environ.get("QFNMX_MOE_DUMP") == "1"
                and getattr(self, "layer_id", -1) == 0
                and forward_batch.forward_mode.is_extend()
            ):  # QFNMX_X_MULTI multi
                import torch as _tmd2

                _tmd2.save(
                    {"x": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_x_%d.pt" % hidden_states.shape[0],
                )  # QFNMX_X_MULTI
                print("[MOE_DUMP2] x=%s" % (tuple(hidden_states.shape),), flush=True)
        except Exception as _e2:
            print("[MOE_DUMP2] fail %s" % (_e2,), flush=True)
        import os as _qfos
        import time as _qftime

        _qft_on = _qfos.environ.get("QFNMX_TIME", "0") == "1"
        if _qft_on:
            torch.musa.synchronize()
            _qft0 = _qftime.perf_counter()
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):
                if get_forward().sp_active:
                    if _sp_moe_keeps_local_rows():
                        with get_forward().scoped(sp_active=False):
                            hidden_states = self.mlp(
                                hidden_states,
                                forward_batch,
                                defer_finalize=False,
                            )
                    else:
                        hidden_states = layernorm_sp.run_replicated_token_rows(
                            hidden_states,
                            lambda full_tokens: self.mlp(
                                full_tokens,
                                forward_batch,
                                defer_finalize=False,
                            ),
                            output_is_tp_partial=not post_experts_output_is_complete(
                                is_tp_path=True
                            ),
                        )
                else:
                    # QFNMX_SKIP_MOE=1：诊断用，跳过 MoE（输出错，只测时间）
                    import os as _os_skipmoe
                    if _os_skipmoe.environ.get("QFNMX_SKIP_MOE", "0") == "1":
                        hidden_states = torch.zeros_like(hidden_states)
                    else:
                        hidden_states = self.mlp(
                            hidden_states,
                            forward_batch,
                            defer_finalize=ffn_exit.defer_moe_finalize,
                        )
            else:
                try:  # QFNMX_MOE_DUMP
                    import os as _omd

                    if (
                        _omd.environ.get("QFNMX_MOE_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and not globals().get("_qfnmx_moe_dumped")
                    ):
                        globals()["_qfnmx_moe_dumped"] = True
                        import torch as _tmd

                        _tmd.save(
                            {"x": hidden_states.detach().float().cpu()},
                            "/home/mccuseradmin/s5000/probe/moe_dump.pt",
                        )
                        print(f"[MOE_DUMP] saved x={tuple(hidden_states.shape)}", flush=True)
                except Exception as _emd:
                    print(f"[MOE_DUMP] fail {_emd}", flush=True)
                hidden_states = self.mlp(hidden_states)
                try:  # QFNMX_MOE_DUMP_OUT
                    import os as _omo

                    if (
                        _omo.environ.get("QFNMX_MOE_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and globals().get("_qfnmx_moe_dumped")
                        and not globals().get("_qfnmx_moe_dumped_out")
                    ):
                        globals()["_qfnmx_moe_dumped_out"] = True
                        import torch as _tmo

                        _tmo.save(
                            {"y": hidden_states.detach().float().cpu()},
                            "/home/mccuseradmin/s5000/probe/moe_dump_out.pt",
                        )
                        print(f"[MOE_DUMP] saved y={tuple(hidden_states.shape)}", flush=True)
                except Exception as _emo:
                    print(f"[MOE_DUMP] fail {_emo}", flush=True)
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3, 10, 47):  # QFNMX_STAGE_MULTI
            _qfnmx_probe("%s_l0_ffn_out_L0" % getattr(self, "layer_id", -1), hidden_states)
        try:  # QFNMX_MOE_DUMP2_OUT
            import os as _omo2

            if (
                _omo2.environ.get("QFNMX_MOE_DUMP") == "1"
                and getattr(self, "layer_id", -1) == 0
                and forward_batch.forward_mode.is_extend()
            ):  # QFNMX_Y_FREE
                import torch as _tmo2

                globals()["_qfnmx_ctr"] = globals().get("_qfnmx_ctr", 0) + 1
                _tmo2.save(
                    {"y": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_y_%d_%d.pt"
                    % (hidden_states.shape[0], globals()["_qfnmx_ctr"]),
                )  # QFNMX_DUMP_CTR  # QFNMX_CAUSAL
                print("[MOE_DUMP2] y=%s" % (tuple(hidden_states.shape),), flush=True)
        except Exception as _e2o:
            print("[MOE_DUMP2] fail %s" % (_e2o,), flush=True)
        if _qft_on:
            torch.musa.synchronize()
            _qfnmx_t_add("ffn", _qftime.perf_counter() - _qft0)
        return ffn_exit.finish(hidden_states)


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    stage_facts = staticmethod(partial(_qwen4_exp_stage_facts, linear_attention=True))

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        self._init_qwen4_exp_layer_extensions(
            config, layer_id, quant_config, prefix, linear_attention=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        _qk = _qt_begin('prep')
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3, 10, 47):  # QFNMX_STAGE_MULTI
            _qfnmx_probe("%s_l0_attn_in_L0" % getattr(self, "layer_id", -1), hidden_states)
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段
            _causal_layer(1000 + 10 * self.layer_id, hidden_states)
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3, 10, 47):  # QFNMX_STAGE_MULTI
            # QFNMX_ATTN_PROBE: 归一化之后（进入 attention 之前）
            _qfnmx_probe("%s_l0_attn_normed_L0" % getattr(self, "layer_id", -1), hidden_states)
        _qt_end(_qk)

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.linear_attn(full_tokens, forward_batch),
                    output_is_tp_partial=True,
                )
            else:
                _qk = _qt_begin('linattn')
                try:  # QFNMX_GDN_DUMP
                    import os as _ogd

                    if (
                        _ogd.environ.get("QFNMX_GDN_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and not globals().get("_qfnmx_gdn_d1")
                    ):
                        globals()["_qfnmx_gdn_d1"] = True
                        import torch as _tgd

                        _tgd.save({"x": hidden_states.detach().float().cpu()},
                                  "/home/mccuseradmin/s5000/probe/gdn_dump.pt")
                        print("[GDN_DUMP] x=%s" % (tuple(hidden_states.shape),), flush=True)
                except Exception as _egd:
                    print("[GDN_DUMP] fail %s" % (_egd,), flush=True)
                import os as _os_la
                if (
                    _os_la.environ.get("QFNMX_SKIP_LINATTN", "0") == "1"
                    and hidden_states.shape[0] <= 16
                ):
                    # 诊断：跳过整段线性注意力（GDN），输出错、只测时间
                    hidden_states = torch.zeros_like(hidden_states)
                else:
                    hidden_states = self.linear_attn(hidden_states, forward_batch)
                if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段
                    _causal_layer(1001 + 10 * self.layer_id, hidden_states)
                try:  # QFNMX_GDN_DUMP_OUT
                    import os as _ogo

                    if (
                        _ogo.environ.get("QFNMX_GDN_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and globals().get("_qfnmx_gdn_d1")
                        and not globals().get("_qfnmx_gdn_d1o")
                    ):
                        globals()["_qfnmx_gdn_d1o"] = True
                        import torch as _tgo

                        _tgo.save({"y": hidden_states.detach().float().cpu()},
                                  "/home/mccuseradmin/s5000/probe/gdn_dump_out.pt")
                        print("[GDN_DUMP] y=%s" % (tuple(hidden_states.shape),), flush=True)
                except Exception as _ego:
                    print("[GDN_DUMP] fail %s" % (_ego,), flush=True)
                _qt_end(_qk)

        _qk = _qt_begin('boundary')
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        if getattr(self, "layer_id", -1) == 0:  # QFNMX_CAUSAL_DUMP 子阶段102
            _causal_layer(102, hidden_states)
        _qt_end(_qk)
        _qk = _qt_begin('ffn')
        _qout = self._run_ffn_stage(hidden_states, forward_batch)
        _qt_end(_qk)
        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段
            _causal_layer(1003 + 10 * self.layer_id, _qout)
        return _qout


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.
        self._qsa_prefill_topk_bridges: list = []
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            rows = hidden_states.shape[0]
            bridges = self._qsa_prefill_topk_bridges
            output = (
                bridges[0][:rows] if bridges and bridges[0].shape[0] >= rows else None
            )
            # A capture records the bridge it is given; the warmup before it
            # allocates one.
            assert output is not None or _current_capture_var.get() is None, (
                "qsa top-k bridge not allocated before capture"
            )
            _breakable_qsa_indexer(
                layer=self,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
            )
            if output is None:  # first run: the break allocated the bridge
                output = bridges[0][:rows]
            return output
        return self._compute_qsa_topk_indices_eager(
            hidden_states=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
        )

    def _compute_qsa_topk_indices_eager(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        indexer_kwargs = {}
        if _shards_rows_over_cp(forward_batch):
            # Prefill CP: this rank's rows select against the index keys of the
            # whole sequence, gathered in token order with the RoPE positions
            # the model split (the batch keeps them whole).
            indexer_kwargs["cp_global_rope_positions"] = (
                forward_batch.mrope_positions
                if positions.ndim == 2
                else forward_batch.positions
            )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            **indexer_kwargs,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        return topk_indices

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        # QFNMX_DBG_QKVG
        if not globals().get('_qfnmx_dbg_qkvg'):
            globals()['_qfnmx_dbg_qkvg'] = True
            for _nm, _t in (('q', q), ('k', k), ('v', v), ('gate', gate)):
                try:
                    _f = _t.float()
                    print('[QFNMX_DBG_QKVG] %s absmax=%.3e nan=%d shape=%s' % (_nm, _f.abs().max().item(), int(_f.isnan().sum()), tuple(_f.shape)), flush=True)
                except Exception as e:
                    print('[QFNMX_DBG_QKVG] %s failed %s' % (_nm, e), flush=True)

        if overlap_indexer:
            with torch.cuda.stream(self.alt_stream):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            if _shards_rows_over_cp(forward_batch) and not get_is_capture_mode():
                from sglang.srt.layers.attention.qsa.glue import (
                    resolve_qsa_sparse_backend,
                )

                # Every CP rank issues the K/V gather before the index-key
                # gather, overlapping it with the indexer's local computation.
                resolve_qsa_sparse_backend(get_attn_backend()).prefetch_cp_kv(
                    self.attn, k, v, forward_batch
                )
            if __import__(chr(111)+chr(115)).environ.get(chr(81)+chr(70)+chr(78)+chr(77)+chr(88)+chr(95)+chr(84)+chr(73)+chr(77)+chr(69), chr(48)) == chr(49):
                import time as _qft2

                torch.musa.synchronize()
                _qi0 = _qft2.perf_counter()
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )
            if __import__(chr(111)+chr(115)).environ.get(chr(81)+chr(70)+chr(78)+chr(77)+chr(88)+chr(95)+chr(84)+chr(73)+chr(77)+chr(69), chr(48)) == chr(49):
                torch.musa.synchronize()
                _qfnmx_t_add("indexer", _qft2.perf_counter() - _qi0)

        # QFNMX_DBG_ATTN_DTYPE
        if not globals().get('_qfnmx_dbg_attn_dtype'):
            globals()['_qfnmx_dbg_attn_dtype'] = True
            try:
                _info = []
                for _name in ('qkv_proj', 'qkv_gate_proj', 'o_proj'):
                    _m = getattr(self, _name, None)
                    if _m is None:
                        continue
                    _w = getattr(_m, 'weight', None)
                    _ws = getattr(_m, 'weight_scale', None)
                    _wsi = getattr(_m, 'weight_scale_inv', None)
                    _info.append(
                        '%s(w=%s ws=%s wsi=%s)' % (
                            _name,
                            None if _w is None else str(_w.dtype),
                            None if _ws is None else str(_ws.dtype),
                            None if _wsi is None else str(_wsi.dtype),
                        )
                    )
                print('[QFNMX_DBG_ATTN_DTYPE] ' + ' '.join(_info), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_DTYPE] failed: %s' % (e,), flush=True)
        _qft_timed = __import__(chr(111)+chr(115)).environ.get(chr(81)+chr(70)+chr(78)+chr(77)+chr(88)+chr(95)+chr(84)+chr(73)+chr(77)+chr(69), chr(48)) == chr(49)
        if _qft_timed:
            import time as _qft3

            torch.musa.synchronize()
            _qa0 = _qft3.perf_counter()
        import os as _qfos2

        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if _qft_timed:
            torch.musa.synchronize()
            _qfnmx_t_add("attn", _qft3.perf_counter() - _qa0)
        # QFNMX_DBG_ATTN_INNER
        if not globals().get('_qfnmx_dbg_attn_inner'):
            globals()['_qfnmx_dbg_attn_inner'] = True
            for _nm, _t in (('attn_out', attn_output),):
                try:
                    _f = _t.float()
                    print('[QFNMX_DBG_ATTN_INNER] %s std=%.4e absmax=%.4e nan=%d shape=%s' % (_nm, _f.std().item(), _f.abs().max().item(), int(_f.isnan().sum()), tuple(_f.shape)), flush=True)
                except Exception as e:
                    print('[QFNMX_DBG_ATTN_INNER] %s failed %s' % (_nm, e), flush=True)
            if gate is not None:
                try:
                    _g = gate.float()
                    print('[QFNMX_DBG_ATTN_INNER] gate std=%.4e absmax=%.4e sigmoid_mean=%.4f' % (_g.std().item(), _g.abs().max().item(), torch.sigmoid(_g).mean().item()), flush=True)
                except Exception as e:
                    print('[QFNMX_DBG_ATTN_INNER] gate failed %s' % (e,), flush=True)
        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        if not globals().get('_qfnmx_dbg_oproj'):
            globals()['_qfnmx_dbg_oproj'] = True
            try:
                _f = attn_output.float()
                print('[QFNMX_DBG_ATTN_INNER] gated std=%.4e absmax=%.4e' % (_f.std().item(), _f.abs().max().item()), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] gated failed %s' % (e,), flush=True)
        output, _ = self.o_proj(attn_output)
        if not globals().get('_qfnmx_dbg_oproj2'):
            globals()['_qfnmx_dbg_oproj2'] = True
            try:
                _f = output.float()
                print('[QFNMX_DBG_ATTN_INNER] o_proj std=%.4e absmax=%.4e' % (_f.std().item(), _f.abs().max().item()), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] o_proj failed %s' % (e,), flush=True)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        _qk = _qt_begin('prep')
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )
        _qt_end(_qk)

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.self_attention(
                        positions=positions,
                        hidden_states=full_tokens,
                        forward_batch=forward_batch,
                    ),
                    output_is_tp_partial=True,
                    total_rows=positions.shape[-1],
                )
            else:
                _qk = _qt_begin('fullattn')
                import os as _os_fa
                if (
                    _os_fa.environ.get("QFNMX_SKIP_FULLATTN", "0") == "1"
                    and hidden_states.shape[0] <= 16
                ):
                    hidden_states = torch.zeros_like(hidden_states)  # 诊断：只测时间
                else:
                    hidden_states = self.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                    )
                _qt_end(_qk)

        _qk = _qt_begin('boundary')
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        _qt_end(_qk)
        _qk = _qt_begin('ffn')
        _qout = self._run_ffn_stage(hidden_states, forward_batch)
        _qt_end(_qk)
        return _qout


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class _QfnmxLmHeadFp8Method:
    """lm_head 的 fp8 block-quant 应用器（给 LogitsProcessor 的 quant_method.apply 用）。"""

    def __init__(self, weight_fp8, scale_inv, block):
        self.weight = weight_fp8
        self.scale = scale_inv
        self.block = block

    def process_weights_after_loading(self, layer):
        # 权重在 _qfnmx_maybe_quantize_lm_head_fp8 里已经量化并挂好，这里无需再做
        return None

    def apply(self, layer, x, bias=None):
        from sglang.srt.layers.quantization.fp8_utils import (
            triton_w8a8_block_fp8_linear,
        )

        return triton_w8a8_block_fp8_linear(
            x, self.weight, self.block, self.scale, None, bias
        )


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        if not self.pp_group.is_first_rank:
            return PPMissingLayer()
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(
            self.layers[layer_id].ple is not None
            for layer_id in range(self.start_layer, self.end_layer)
        )
        # QFNMX_PLE_HARD_OFF: 环境变量关掉时彻底不走 PLE 路径
        import os as _os_ple

        if _os_ple.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
            self.has_ple = False
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            # QFNMX_PROBE
            if not getattr(self, "_qfnmx_probed", False):
                self._qfnmx_probed = True
                _h = hidden_states.float()
                print(
                    f"[QFNMX_PROBE] embed: shape={tuple(_h.shape)} "
                    f"mean={_h.mean().item():.4e} std={_h.std().item():.4e} "
                    f"nan={int(_h.isnan().sum())} inf={int(_h.isinf().sum())}",
                    flush=True,
                )
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            # Only the first stage embeds multimodal inputs; the last stage needs
            # them for the MTP draft prefill, so relay them with the hidden states.
            mm_input_embeds = pp_proxy_tensors.tensors.get("mm_input_embeds")
            if mm_input_embeds is not None:
                forward_batch.mm_input_embeds = mm_input_embeds
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        shards_rows = _shards_rows_over_cp(forward_batch)
        if shards_rows:
            hidden_states, positions = cp_split_before_forward(
                hidden_states, positions, forward_batch
            )

        breakable_ple = (
            self.has_ple
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend()
        )
        ple_batch = None
        if breakable_ple:
            ple_batch = _BreakablePLEBatch()
            _breakable_prepare_ple_batch(
                input_ids=input_ids,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
                holder=ple_batch,
            )
        elif self.has_ple:
            ple_batch = _prepare_ple_batch(
                input_ids=input_ids,
                forward_batch=forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
        aux_hidden_states = AuxHiddenStateList()
        normalized_input = None
        # QFNMX_CAUSAL_DUMP: layer=-1 表示 embedding 之后、第 0 层之前
        _causal_layer(-1, hidden_states)
        for i in range(self.start_layer, self.end_layer):
            try:  # QFNMX 调试：广播当前层号，供 fused_experts 内的探针同层配对
                from sglang.srt.layers.moe.qfnmx_layer_ctx import set_layer as _set_layer

                _set_layer(i)
            except Exception:
                pass
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    if breakable_ple:
                        _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                    else:
                        next_ple.start_prefetch(
                            batch=ple_batch, forward_batch=forward_batch
                        )
            next_norm = None
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank:
                next_norm = self.hyper_connection_mixer.hc_norm
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(normalized_input, next_norm) as norms,
            ):
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

            # QFNMX_CAUSAL_DUMP: 逐层因果性判据（进程内比对，见文件头 _causal_layer）。
            _causal_layer(i, hidden_states)

            normalized_input = norms.output
            # QFNMX_LAYER_PROBE
            if i in (0, 1, 2, 3, 47) and not getattr(self, "_qfnmx_lp", None):
                pass
            if i in (0, 1, 2, 3, 47) and __import__("os").environ.get(
                "QFNMX_LAYER_PROBE", "0"
            ) == "1":  # QFNMX_LAYER_PROBE_GATED
                _seen = getattr(self, "_qfnmx_layer_seen", None)
                if _seen is None:
                    _seen = set()
                    self._qfnmx_layer_seen = _seen
                # QFNMX_LAYER_PROBE_V2: 允许多次打印（prefill vs decode 对比用）
                if len(_seen) < 200 and (i, len(_seen)) not in _seen:
                    _seen.add((i, len(_seen)))
                    _h = hidden_states.float()
                    # QFNMX_STREAM_PROBE: 逐流统计
                    try:
                        _w = _h.shape[-1]
                        if _w % 4 == 0 and _h.dim() == 2:
                            _v = _h.view(_h.shape[0], 4, _w // 4)
                            _std = [round(_v[:, _k].std().item(), 4) for _k in range(4)]
                            print(
                                f"[QFNMX_STREAM_PROBE] layer={i} std_per_stream={_std}",
                                flush=True,
                            )
                    except Exception as _e:
                        print(f"[QFNMX_STREAM_PROBE] failed: {_e}", flush=True)
                    _fm = str(getattr(forward_batch, "forward_mode", "?"))
                    try:  # QFNMX_ROW_FILE: 写 JSONL，便于精确配对
                        import json as _json
                        _rn = _h.shape[0]
                        _ra = _h.abs().amax(dim=-1).tolist()
                        with open("/home/mccuseradmin/s5000/probe/row_probe.jsonl", "a") as _f:
                            _f.write(_json.dumps({"layer": i, "mode": _fm, "rows": _rn,
                                                  "rowabs": _ra}) + "\n")
                    except Exception as _e3:
                        print(f"[QFNMX_ROW_FILE] failed {_e3}", flush=True)
                    try:
                        _rn = _h.shape[0]
                        if _rn <= 128:
                            _ra = _h.abs().amax(dim=-1)
                            _vals = ",".join(f"{v:.4e}" for v in _ra.tolist())
                            print(f"[QFNMX_ROW_PROBE] layer={i} mode={_fm} rows={_rn} "
                                  f"rowabs=[{_vals}]", flush=True)
                    except Exception as _e2:
                        print(f"[QFNMX_ROW_PROBE] failed {_e2}", flush=True)
                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} mode={_fm} rows={_h.shape[0]} "
                        f"mean={_h.mean().item():.4e} absmax={_h.abs().max().item():.4e} "
                        f"lastmean={_h[-1].mean().item():.4e} lastabsmax={_h[-1].abs().max().item():.4e}",
                        flush=True,
                    )

        if breakable_ple:
            _breakable_commit_ple_batch(batch=ple_batch)
        else:
            _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        if not self.pp_group.is_last_rank:
            # The streams ride in the widened hidden state: the FFN write-back
            # already wrote them, so to_pp sends no separate residual.
            proxy_tensors = residual_batch.to_pp(hidden_states, forward_batch)
            if forward_batch.mm_input_embeds is not None:
                proxy_tensors["mm_input_embeds"] = forward_batch.mm_input_embeds
            return proxy_tensors

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, normalized_input),
        )
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @staticmethod
    def _captured_hc_hidden_states(
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        if not layernorm_sp.runs_sp(forward_batch.forward_mode):
            return hidden_states
        capture = forward_batch.capture_hidden_mode
        if capture is None or not capture.need_capture():
            return None
        return layernorm_sp.sp_exit_gather(
            hidden_states,
            num_tokens=input_ids.shape[0],
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, PPProxyTensors):
            return model_output
        if isinstance(model_output, tuple):
            hidden_states, self.last_hc_hidden_states = model_output
            self.last_hc_hidden_states = self._captured_hc_hidden_states(
                self.last_hc_hidden_states,
                input_ids,
                forward_batch,
            )
            return hidden_states
        return model_output


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("model.layers.")

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return "QFNMX_NOFUSE: 因果性验证，强制关闭 shared expert 融合"  # QFNMX_NOFUSE

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        if os.environ.get("XIAOTU_SKIP_VISION", "0") == "1":
            config.language_model_only = True
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not getattr(self, "language_model_only", True)
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvzba.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvzba.", "in_proj_z.", 3),
            ("in_proj_qkvzba.", "in_proj_b.", 4),
            ("in_proj_qkvzba.", "in_proj_a.", 5),
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`, so the
        # mapping has to cover one more expert than the config declares.
        num_fused_shared_experts = 0
        if _use_aiter:
            for module in self.modules():
                fused = getattr(module, "num_fused_shared_experts", 0)
                if fused:
                    num_fused_shared_experts = fused
                    break
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb,
            loaded_weight: torch.Tensor,
            row_start: int,
            row_end: int,
            dest: str = "weight",
        ) -> None:
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                table = getattr(emb, dest)
                table.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=table.device, dtype=table.dtype
                    )
                )

        # Print warning once per load_weights() call
        ple_warned_downcast = False

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.(weight|scale)$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if match.group(2) == "scale":
                # fp6 packed rows carry one fp32 scale per row; the offload
                # table indexes them by local row, so route through the
                # row-copy mapping like the codes.
                if not isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    raise ValueError(
                        f"{name}: fp6 PLE row scales need an offloaded table "
                        "(ple_offload_embedding)"
                    )
                if emb.weight.dtype != torch.uint8:
                    # A bf16/fp8 checkpoint with a stray scale tensor: skip it.
                    return True
                shard_size = (
                    emb.org_vocab_size + ple_num_sync_shards - 1
                ) // ple_num_sync_shards
                copy_ple_rows_to_tp_embedding(
                    emb,
                    loaded_weight,
                    shard_idx * shard_size,
                    shard_idx * shard_size + loaded_weight.shape[0],
                    dest="row_scales",
                )
                loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.row_scales")
                return True
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if emb.weight.dtype == torch.uint8 and loaded_weight.dtype != torch.uint8:
                raise ValueError(
                    f"{name}: ple_embedding_dtype='fp6_e2m3' expects packed "
                    f"uint8 shard weights, got {loaded_weight.dtype}"
                )
            if loaded_weight.dtype == torch.uint8 and emb.weight.dtype != torch.uint8:
                raise ValueError(
                    f"{name}: packed fp6 (uint8) checkpoint but the embedding "
                    f"storage is {emb.weight.dtype}; set "
                    'text_config.ple_embedding_dtype="fp6_e2m3"'
                )
            if getattr(emb, "_segments", None) is not None:
                # safetensors backend: the gather kernel reads this very
                # tensor off disk, so there is nothing to copy -- mark it
                # loaded and let the reader skip the bytes.
                loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
                return True
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not ple_warned_downcast:
                    ple_warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and (
                getattr(self, "language_model_only", True)
                or os.environ.get("XIAOTU_SKIP_VISION", "0") == "1"
            ):
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                import os as _os

                if _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
                    # QFNMX skip ple weights: PLE 关闭时不加载其权重
                    continue
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            if (
                not self.pp_group.is_last_rank
                and "model.hyper_connection_mixer." in name
            ):
                continue

            if (
                _use_aiter
                and num_fused_shared_experts > 0
                and "mlp.shared_expert." in name
            ):
                # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{num_experts}.",
                )

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else expert_params_mapping
                )
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    # QFNMX skip ple names
                    import os as _os

                    if (
                        _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1"
                        and ".ple." in name
                    ):
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        for mod_prefix, ple_mod in ple_modules.items():
            # A uint8 table only decodes with its row scales; silent zeros
            # would serve garbage embeddings, so fail the load instead.
            if getattr(ple_mod.ngram_embedding, "_is_fp6", False) and (
                f"{mod_prefix}.ngram_embedding.row_scales" not in loaded_shard_params
            ):
                raise ValueError(
                    f"{mod_prefix}.ngram_embedding: packed fp6 shards carry "
                    "shard_N.scale row scales, but none were loaded"
                )

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                # QFNMX skip finalize: 0.5.16 的 GDN 无 fused in-proj（不改变其计算路径）
                _fin = getattr(module, "finalize_fused_in_proj", None)
                if _fin is not None:
                    _fin()

        self._qfnmx_maybe_quantize_lm_head_fp8()
        self._qfnmx_maybe_quantize_shared_expert_fp8()
        self._maybe_quantize_lm_head()
        self._qfnmx_maybe_gc_tune()
        if get_exec().features.enable_fp8_shared_expert:
            n = quantize_shared_experts_fp8_block128(self)
            if n:
                logger.info(
                    "Quantized %d shared-expert projections to FP8 e4m3 with "
                    "128x128 block scales",
                    n,
                )
        if get_exec().features.enable_fp8_hc_mix:
            from sglang.srt.layers.fp8_hc_mix import quantize_hc_mix_to_mxfp8

            # The MTP draft builds its own GatedResiduals through this model
            # class with is_nextn=True and a separate load_weights, which
            # deliberately omits this call: the draft stays BF16.
            cfg = getattr(self.config, "text_config", self.config)
            n = quantize_hc_mix_to_mxfp8(
                self.model, last_layer=int(cfg.num_hidden_layers) - 1
            )
            if n:
                logger.info(
                    "Quantized %d HC mix modules to MXFP8 (last layer left BF16)",
                    n,
                )

        try:  # QFNMX_QUANT_TABLE：按模型卡"启动完整性检查"核对每个模块实际用的量化方法
            import os as _os_q
            import re as _re_q
            from collections import Counter as _C_q

            if _os_q.path.exists(
                "/home/mccuseradmin/s5000/probe/gates/quant_table"
            ):
                _tab = _C_q()
                for _n, _m in self.named_modules():
                    _qm = getattr(_m, "quant_method", None)
                    if _qm is None:
                        continue
                    _pat = _re_q.sub(r"\.\d+\.", ".N.", _n)
                    _w = getattr(_m, "weight", None)
                    _dt = str(getattr(_w, "dtype", None)).replace("torch.", "")
                    _sc = ",".join(
                        _k for _k in ("weight_scale", "weight_scale_inv",
                                      "weight_scale_2", "input_scale")
                        if getattr(_m, _k, None) is not None
                    ) or "-"
                    _tab[(_pat, type(_qm).__name__, _dt, _sc)] += 1
                for (_pat, _cn, _dt, _sc), _c in sorted(_tab.items()):
                    print(
                        "[QUANT_TABLE] %-58s %-26s w=%-12s scales=%-32s x%d"
                        % (_pat, _cn, _dt, _sc, _c),
                        flush=True,
                    )
        except Exception as _e_q:
            print("[QUANT_TABLE] fail %s" % (_e_q,), flush=True)
        return loaded_params



    def _qfnmx_maybe_quantize_lm_head_fp8(self) -> None:
        """QFNMX_LM_HEAD_FP8=1：把 bf16 lm_head 权重压成 fp8 e4m3 + 128x128 block scales。

        lm_head 每步都要整表读（bf16 时每 rank 1.27 GB），是图外串行时间里的大头。
        量化在**加载期一次性**完成，对 decode CUDA 图捕获安全。
        """
        import os as _os_lmh

        if _os_lmh.environ.get("QFNMX_LM_HEAD_FP8", "0") != "1":
            return
        try:
            import torch as _t

            head = getattr(self, "lm_head", None)
            if head is None or not hasattr(head, "weight"):
                return
            w = head.weight
            if w.dtype != _t.bfloat16 or getattr(head, "_qfnmx_fp8", None) is not None:
                return
            N, K = int(w.shape[0]), int(w.shape[1])
            blk = 128
            if N % blk or K % blk:
                print(f"[QFNMX_LM_HEAD_FP8] skip: shape {N}x{K} not divisible by {blk}", flush=True)
                return
            w3 = w.detach().view(N // blk, blk, K // blk, blk)
            amax = w3.abs().amax(dim=(1, 3)).clamp(min=1e-8)
            scale = (amax / 448.0).to(_t.float32)
            q = (w3 / scale[:, None, :, None]).to(_t.float8_e4m3fn).view(N, K)
            head.weight = _t.nn.Parameter(q, requires_grad=False)
            head._qfnmx_fp8 = True
            head.quant_method = _QfnmxLmHeadFp8Method(q, scale, [blk, blk])
            print(
                f"[QFNMX_LM_HEAD_FP8] quantized lm_head {N}x{K} -> fp8 e4m3 "
                f"(每步 {N * K * 2 / 1e9:.2f} GB -> {N * K / 1e9:.2f} GB)",
                flush=True,
            )
        except Exception as _e_lmh:
            print(f"[QFNMX_LM_HEAD_FP8] failed: {_e_lmh}", flush=True)

    def _qfnmx_maybe_quantize_shared_expert_fp8(self) -> None:
        """QFNMX_SHARED_FP8=1：把共享专家的两个投影压成 fp8 e4m3 + 128x128 block scales。

        共享专家是 bf16（不在 quant 配置里），每步每 rank 要读 ~629 MB（48 层 × 13 MB，
        且是复制而非分片）。压成 fp8 后减半，按 574 GB/s 折算约省 0.5 ms/步。
        加载期一次性完成，对 decode 图捕获安全；apply 复用 triton_w8a8_block_fp8_linear
        （MUSA 可用，与 lm_head 的 fp8 化同一套）。
        """
        import os as _os_se

        if _os_se.environ.get("QFNMX_SHARED_FP8", "0") != "1":
            return
        try:
            import torch as _t

            n_done = 0
            for name, mod in self.named_modules():
                if ".shared_expert" not in name and ".shared_expert_gate" not in name:
                    continue
                w = getattr(mod, "weight", None)
                if w is None or w.dtype != _t.bfloat16 or w.dim() != 2:
                    continue
                if getattr(mod, "_qfnmx_fp8", None) is not None:
                    continue
                N, K = int(w.shape[0]), int(w.shape[1])
                blk = 128
                if N % blk or K % blk:
                    continue
                w3 = w.detach().view(N // blk, blk, K // blk, blk)
                amax = w3.abs().amax(dim=(1, 3)).clamp(min=1e-8)
                scale = (amax / 448.0).to(_t.float32)
                q = (w3 / scale[:, None, :, None]).to(_t.float8_e4m3fn).view(N, K)
                mod.weight = _t.nn.Parameter(q, requires_grad=False)
                mod._qfnmx_fp8 = True
                mod.quant_method = _QfnmxLmHeadFp8Method(q, scale, [blk, blk])
                n_done += 1
            if n_done:
                print(
                    f"[QFNMX_SHARED_FP8] quantized {n_done} shared-expert projections to fp8 e4m3",
                    flush=True,
                )
        except Exception as _e_se2:
            print(f"[QFNMX_SHARED_FP8] failed: {_e_se2}", flush=True)

    def _qfnmx_maybe_gc_tune(self) -> None:
        """QFNMX_GC=freeze|off：加载完成后冻结/关闭 Python GC（降低高并发 host 抖动）。"""
        import gc as _gc
        import os as _os_gc

        mode = _os_gc.environ.get("QFNMX_GC", "")
        if mode not in ("freeze", "off"):
            return
        try:
            _gc.collect()
            _gc.freeze()
            if mode == "off":
                _gc.disable()
            print(
                f"[QFNMX_GC] mode={mode} frozen={_gc.get_freeze_count()} "
                f"enabled={_gc.isenabled()}",
                flush=True,
            )
        except Exception as _e_gc:
            print(f"[QFNMX_GC] failed: {_e_gc}", flush=True)

    def _maybe_quantize_lm_head(self) -> None:
        # One-shot swap at load time, never lazy: the decode CUDA graphs must
        # capture the final head form. The NEXTN draft shares this module via
        # set_lm_head_from_target, so quantizing here covers both runners.
        features = get_exec().features
        dtype = features.lm_head_dtype
        if dtype == "bf16":
            return
        if not self.pp_group.is_last_rank or self.config.tie_word_embeddings:
            return
        # The packed formats own the lm_head apply path and cannot serve FP32
        # logits. (The NVFP4 draft head copies the *dense* weight, so it is
        # checked below only for formats that drop it.)
        if features.enable_fp32_lm_head:
            logger.warning(
                "--lm-head-dtype %s does not support FP32 logits; keeping the "
                "BF16 head",
                dtype,
            )
            return
        if dtype == "fp6_e2m3" and features.enable_nvfp4_draft_lm_head:
            # fp6_e2m3 releases the dense weight the draft copy is built from;
            # the fp8 formats keep an fp8 container the draft path ignores.
            logger.warning(
                "--lm-head-dtype fp6_e2m3 is not supported together with "
                "--enable-nvfp4-draft-lm-head; keeping the BF16 head"
            )
            return
        if quantize_lm_head(self.lm_head, dtype):
            blk = lm_head_block_size(dtype)
            logger.info(
                "Quantized lm_head to %s codes with %dx%d block scales",
                dtype,
                blk,
                blk,
            )

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.quantization.unquant import precompile_sm107_splitk_tactics

        if precompile_sm107_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """Alias for Qwen4-MoE checkpoints declaring architectures=["Qwen4MoeForConditionalGeneration"]."""


EntryClass = [Qwen4ExpForConditionalGeneration, Qwen4MoeForConditionalGeneration]


# ===================== QFNMX_PROF_HOOK =====================
def _qfnmx_install_prof_hook():
    import os as _os

    # QFNMX_STEP_LOG=1：只打 per-step CPU 时间，不启 torch.profiler（避免 profiler 自身开销）
    _want_prof = _os.environ.get("QFNMX_PROF", "0") == "1"
    _want_log = _os.environ.get("QFNMX_STEP_LOG", "0") == "1"
    if not (_want_prof or _want_log):
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    if cls is None:
        return
    _orig = cls.forward
    _st = {"n": 0, "prof": None, "printed": False}

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        _st["n"] += 1
        n = _st["n"]
        if n <= 2:
            return _orig(self, *a, **kw)
        if n == 3 and _want_prof:
            try:
                # QFNMX_PROF_SHAPES / QFNMX_PROF_STACK：定位"神秘形状 kernel"时打开
                _rec_shape = _os.environ.get("QFNMX_PROF_SHAPES", "0") == "1"
                _with_stack = _os.environ.get("QFNMX_PROF_STACK", "0") == "1"
                _st["prof"] = _t.profiler.profile(
                    activities=[
                        _t.profiler.ProfilerActivity.CPU,
                        _t.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=_rec_shape,
                    with_stack=_with_stack,
                )
                _st["prof"].__enter__()
                print("[QFNMX_PROF] profiler started", flush=True)
            except Exception as e:  # profiler 不可用时不阻塞
                print(f"[QFNMX_PROF] profiler unavailable: {e}", flush=True)
                _st["prof"] = None
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        if n >= 3:
            try:
                _t.musa.synchronize()
            except Exception:
                try:
                    _t.cuda.synchronize()
                except Exception:
                    pass
        t2 = _time.perf_counter()
        print(
            "[QFNMX_PROF] step=%d cpu=%.1fms sync_wait=%.1fms total=%.1fms"
            % (n, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3),
            flush=True,
        )
        if _want_prof and n >= 8 and not _st["printed"]:
            _st["printed"] = True
            p = _st.get("prof")
            if p is not None:
                try:
                    p.__exit__(None, None, None)
                except Exception:
                    pass
                try:
                    ka = p.key_averages()
                    for _sort, _tag in (
                        ("self_cpu_time_total", "CPU"),
                        ("self_cuda_time_total", "DEV"),
                    ):
                        try:
                            print(
                                f"[QFNMX_PROF] === top by {_tag} ===",
                                flush=True,
                            )
                            print(ka.table(sort_by=_sort, row_limit=30), flush=True)
                            if _os.environ.get("QFNMX_PROF_SHAPES", "0") == "1":
                                try:
                                    kb = p.key_averages(group_by_input_shape=True)
                                    print(
                                        kb.table(sort_by="self_cuda_time_total", row_limit=40),
                                        flush=True,
                                    )
                                except Exception as _e2:
                                    print(f"[QFNMX_PROF] shape table failed: {_e2}", flush=True)
                            # QFNMX_PROF_STACK_KEYS=a,b：按 kernel 名子串打印 Python 栈，
                            # 用来把"神秘形状的 kernel"归因到具体模块/算子。
                            _keys = _os.environ.get("QFNMX_PROF_STACK_KEYS", "")
                            if _keys:
                                _want = [t for t in _keys.split(",") if t]
                                _seen = set()
                                for _ev in p.events():
                                    try:
                                        if not any(t in _ev.name for t in _want):
                                            continue
                                        if _ev.name in _seen:
                                            continue
                                        _seen.add(_ev.name)
                                        print(
                                            f"[PROF_STACK] {_ev.name[:70]} "
                                            f"={_ev.device_time_total/1000.0:.1f}ms",
                                            flush=True,
                                        )
                                        for _fr in (getattr(_ev, "stack", None) or [])[-14:]:
                                            print(f"    {_fr}", flush=True)
                                    except Exception:
                                        pass
                        except Exception as e:
                            print(f"[QFNMX_PROF] table {_tag} failed: {e}", flush=True)
                        # QFNMX_PROF_SHAPES=1：按输入形状分组，用来把 kernel 归因到具体算子
                        if _os.environ.get("QFNMX_PROF_SHAPES", "0") == "1":
                            try:
                                kb = p.key_averages(group_by_input_shape=True)
                                print("[QFNMX_PROF] === by input shape ===", flush=True)
                                print(
                                    kb.table(sort_by="self_cuda_time_total", row_limit=40),
                                    flush=True,
                                )
                            except Exception as _e3:
                                print(f"[QFNMX_PROF] shape table failed: {_e3}", flush=True)
                except Exception as e:
                    print(f"[QFNMX_PROF] key_averages failed: {e}", flush=True)
        return out

    cls.forward = _wrapper


_qfnmx_install_prof_hook()
# =================== end QFNMX_PROF_HOOK ===================


# ===================== QFNMX_PROF_HOOK2 =====================
def _qfnmx_install_prof_hook2():
    import os as _os

    if _os.environ.get("QFNMX_PROF2", "0") != "1":
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "prof": None, "done": False}

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and _st["prof"] is None and not _st["done"]:
            try:
                _st["prof"] = _t.profiler.profile(
                    activities=[
                        _t.profiler.ProfilerActivity.CPU,
                        _t.profiler.ProfilerActivity.CUDA,
                    ]
                )
                _st["prof"].__enter__()
                print("[QFNMX_PROF2] started at decode step 4", flush=True)
            except Exception as e:
                print(f"[QFNMX_PROF2] profiler unavailable: {e}", flush=True)
                _st["done"] = True
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        if is_dec and _st["prof"] is not None:
            try:
                _t.musa.synchronize()
            except Exception:
                pass
            t2 = _time.perf_counter()
            print(
                "[QFNMX_PROF2] dec_step=%d cpu=%.1fms wait=%.1fms"
                % (_st["dec"], (t1 - t0) * 1e3, (t2 - t1) * 1e3),
                flush=True,
            )
            if _st["dec"] >= 8 and not _st["done"]:
                _st["done"] = True
                p = _st["prof"]
                try:
                    p.__exit__(None, None, None)
                except Exception:
                    pass
                ka = p.key_averages()
                rows = []
                for e in ka:
                    try:
                        rows.append(
                            (
                                e.key,
                                int(e.count),
                                e.self_cpu_time_total / 1e3,  # ms
                                e.self_device_time_total / 1e3 if hasattr(e, "self_device_time_total") else 0.0,
                            )
                        )
                    except Exception:
                        pass
                print("[QFNMX_PROF2] ===== top 25 by CPU ms =====", flush=True)
                for k, c, cpu, dev in sorted(rows, key=lambda r: -r[2])[:25]:
                    print(f"  {cpu:9.1f}ms  n={c:<7d} dev={dev:8.1f}ms  {k[:70]}", flush=True)
                print("[QFNMX_PROF2] ===== top 25 by count =====", flush=True)
                for k, c, cpu, dev in sorted(rows, key=lambda r: -r[1])[:25]:
                    print(f"  n={c:<7d} {cpu:9.1f}ms  dev={dev:8.1f}ms  {k[:70]}", flush=True)
        return out

    cls.forward = _wrapper


_qfnmx_install_prof_hook2()
# =================== end QFNMX_PROF_HOOK2 ===================


# ===================== QFNMX_CPROF_HOOK =====================
def _qfnmx_install_cprof_hook():
    import os as _os

    if _os.environ.get("QFNMX_CPROF", "0") != "1":
        return
    import cProfile as _cp
    import functools as _ft
    import io as _io
    import pstats as _ps

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            pr = _cp.Profile()
            pr.enable()
            out = _orig(self, *a, **kw)
            pr.disable()
            buf = _io.StringIO()
            st = _ps.Stats(pr, stream=buf).sort_stats("cumulative")
            st.print_stats(35)
            print("[QFNMX_CPROF] ===== cumulative =====", flush=True)
            for line in buf.getvalue().splitlines():
                print("[QFNMX_CPROF] " + line[:150], flush=True)
            buf2 = _io.StringIO()
            _ps.Stats(pr, stream=buf2).sort_stats("tottime").print_stats(25)
            print("[QFNMX_CPROF] ===== tottime =====", flush=True)
            for line in buf2.getvalue().splitlines():
                print("[QFNMX_CPROF] " + line[:150], flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_hook()
# =================== end QFNMX_CPROF_HOOK ===================


# ===================== QFNMX_CPROF_AGG =====================
def _qfnmx_install_cprof_agg():
    import os as _os

    if _os.environ.get("QFNMX_CPROF_AGG", "0") != "1":
        return
    import cProfile as _cp
    import functools as _ft

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            pr = _cp.Profile()
            pr.enable()
            out = _orig(self, *a, **kw)
            pr.disable()
            import pstats as _ps2

            stats = _ps2.Stats(pr).stats
            by_file = {}
            by_func = []
            for func, _rec in stats.items():
                cc, nc, tt, ct = _rec[0], _rec[1], _rec[2], _rec[3]
                try:
                    fname, lineno, name = func.filename, func.lineno, func.name
                except AttributeError:
                    fname, lineno, name = func[0], func[1], func[2]
                key = fname.split("/python/")[-1] if "/python/" in fname else fname
                rec = by_file.setdefault(key, [0.0, 0, 0.0])
                rec[0] += tt
                rec[1] += nc
                rec[2] += ct
                by_func.append((tt, nc, ct, key, name, lineno))
            print("[QFNMX_AGG] ===== top files by self time =====", flush=True)
            for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][0])[:14]:
                print(f"  self={tt*1e3:8.1f}ms calls={nc:<7d} cum={ct*1e3:8.1f}ms {k[:75]}", flush=True)
            print("[QFNMX_AGG] ===== top files by call count =====", flush=True)
            for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][1])[:14]:
                print(f"  calls={nc:<7d} self={tt*1e3:8.1f}ms {k[:75]}", flush=True)
            print("[QFNMX_AGG] ===== top funcs by self time =====", flush=True)
            for tt, nc, ct, key, name, lineno in sorted(by_func, key=lambda r: -r[0])[:18]:
                print(f"  self={tt*1e3:8.1f}ms calls={nc:<6d} {key.split('/')[-1]}:{lineno}({name[:34]})", flush=True)
            print("[QFNMX_AGG] ===== top funcs by call count =====", flush=True)
            for tt, nc, ct, key, name, lineno in sorted(by_func, key=lambda r: -r[1])[:18]:
                print(f"  calls={nc:<7d} self={tt*1e3:8.1f}ms {key.split('/')[-1]}:{lineno}({name[:34]})", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_agg()
# =================== end QFNMX_CPROF_AGG ===================


# ===================== QFNMX_CPROF_DUMP =====================
def _qfnmx_install_cprof_dump():
    import os as _os

    if _os.environ.get("QFNMX_CPROF_DUMP", "0") != "1":
        return
    import cProfile as _cp
    import functools as _ft

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            pr = _cp.Profile()
            pr.enable()
            out = _orig(self, *a, **kw)
            pr.disable()
            path = _os.environ.get(
                "QFNMX_CPROF_PATH", "/home/mccuseradmin/s5000/probe/dec.prof"
            )
            try:
                pr.dump_stats(path)
                print(f"[QFNMX_CPROF_DUMP] wrote {path}", flush=True)
            except Exception as e:
                print(f"[QFNMX_CPROF_DUMP] dump failed: {e}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_dump()
# =================== end QFNMX_CPROF_DUMP ===================


# ===================== QFNMX_GPU_STEP =====================
def _qfnmx_install_gpu_step():
    import os as _os

    if _os.environ.get("QFNMX_GPU_STEP", "0") != "1":
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "t": 0.0, "cpu": 0.0, "n": 0, "ev": None}

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if not is_dec:
            return _orig(self, *a, **kw)
        _st["dec"] += 1
        if _st["dec"] < 3:
            return _orig(self, *a, **kw)
        if _st["ev"] is None:
            _st["ev"] = (_t.musa.Event(enable_timing=True), _t.musa.Event(enable_timing=True))
        s_ev, e_ev = _st["ev"]
        s_ev.record()
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        e_ev.record()
        _st["cpu"] += t1 - t0
        _st["n"] += 1
        if _st["n"] >= 10:
            _t.musa.synchronize()
            _st["t"] += s_ev.elapsed_time(e_ev)
            gpu_ms = _st["t"] / _st["n"]
            cpu_ms = _st["cpu"] / _st["n"] * 1e3
            print(
                "[QFNMX_GPU_STEP] steps=%d gpu=%.1fms/step cpu=%.1fms/step "
                "gpu_only_tok_s=%.1f"
                % (_st["n"], gpu_ms, cpu_ms, 1000.0 / gpu_ms if gpu_ms > 0 else 0),
                flush=True,
            )
            _st.update({"t": 0.0, "cpu": 0.0, "n": 0})
        return out

    cls.forward = _wrapper


_qfnmx_install_gpu_step()
# =================== end QFNMX_GPU_STEP ===================


# ===================== QFNMX_OP_COUNT =====================
def _qfnmx_install_op_counter():
    import os as _os

    if _os.environ.get("QFNMX_OP_COUNT", "0") != "1":
        return
    import collections as _col
    import functools as _ft

    import torch as _t
    from torch.utils._python_dispatch import TorchDispatchMode

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    class _Counter(TorchDispatchMode):
        def __init__(self):
            self.c = _col.Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.c[func.name() if hasattr(func, "name") else str(func)] += 1
            return func(*args, **(kwargs or {}))

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            cnt = _Counter()
            with cnt:
                out = _orig(self, *a, **kw)
            tot = sum(cnt.c.values())
            print(f"[QFNMX_OP_COUNT] total aten ops in one decode step = {tot}", flush=True)
            print("[QFNMX_OP_COUNT] top 26 by count:", flush=True)
            for k, v in cnt.c.most_common(26):
                print(f"   {v:7d}  {k}", flush=True)
            print("[QFNMX_OP_COUNT] op families:", flush=True)
            fam = _col.Counter()
            for k, v in cnt.c.items():
                base = k.split(".")[0]
                fam[base] += v
            for k, v in fam.most_common(12):
                print(f"   {v:7d}  {k}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_op_counter()
# =================== end QFNMX_OP_COUNT ===================


# ===================== QFNMX_OP_TIMER =====================
def _qfnmx_install_op_timer():
    import os as _os

    if _os.environ.get("QFNMX_OP_TIMER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import time as _time

    import torch as _t
    from torch.utils._python_dispatch import TorchDispatchMode

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    class _Timer(TorchDispatchMode):
        def __init__(self):
            self.cnt = _col.Counter()
            self.tot = _col.Counter()
            self.callers = {}

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.name() if hasattr(func, "name") else str(func)
            t0 = _time.perf_counter()
            out = func(*args, **(kwargs or {}))
            dt = _time.perf_counter() - t0
            self.cnt[name] += 1
            self.tot[name] += dt
            if name in ("aten::mm", "aten::view", "aten::mul.Tensor"):
                try:
                    import inspect as _insp

                    fr = _insp.stack()[1]
                    self.callers.setdefault(name, _col.Counter())[
                        f"{fr.filename.split('/')[-1]}:{fr.lineno}"
                    ] += 1
                except Exception:
                    pass
            return out

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            tm = _Timer()
            t0 = _time.perf_counter()
            with tm:
                out = _orig(self, *a, **kw)
            wall = _time.perf_counter() - t0
            total = sum(tm.tot.values())
            print(
                f"[QFNMX_OP_TIMER] ops={sum(tm.cnt.values())} op_time={total*1e3:.1f}ms wall={wall*1e3:.1f}ms",
                flush=True,
            )
            print("[QFNMX_OP_TIMER] top by total CPU:", flush=True)
            for k, v in tm.tot.most_common(20):
                print(
                    f"   {v*1e3:8.1f}ms n={tm.cnt[k]:<6d} avg={v/tm.cnt[k]*1e6:6.1f}us  {k}",
                    flush=True,
                )
            for k, c in tm.callers.items():
                print(f"[QFNMX_OP_TIMER] callers of {k}: {c.most_common(4)}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_op_timer()
# =================== end QFNMX_OP_TIMER ===================


# ===================== QFNMX_SAMPLER =====================
def _qfnmx_install_sampler():
    import os as _os

    if _os.environ.get("QFNMX_SAMPLER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import sys as _sys
    import threading as _th
    import time as _time

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {
        "thread": None,
        "stop": False,
        "counts": _col.Counter(),
        "lines": _col.Counter(),
        "steps": 0,
        "printed": False,
    }

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    def _sampler(main_id):
        while not _st["stop"]:
            fr = _sys._current_frames().get(main_id)
            if fr is not None:
                func = fr.f_code.co_name
                fname = fr.f_code.co_filename
                lineno = fr.f_lineno
                short = fname.split("/sglang/")[-1]
                _st["counts"][f"{short}:{lineno}({func[:26]})"] += 1
            _time.sleep(0.0005)

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["steps"] += 1
            _start_sampling = _st["steps"] >= 4 and _st["steps"] <= 9
            if _start_sampling and _st["thread"] is None:
                t = _th.Thread(
                    target=_sampler, args=(_th.main_thread().ident,), daemon=True
                )
                t.start()
                _st["thread"] = t
                print("[QFNMX_SAMPLER] sampling started", flush=True)
            if _st["steps"] == 10 and not _st["printed"]:
                _st["printed"] = True
                _st["stop"] = True
                tot = sum(_st["counts"].values())
                print(f"[QFNMX_SAMPLER] samples={tot}", flush=True)
                for k, v in _st["counts"].most_common(35):
                    print(f"   {v:6d} ({v/max(tot,1)*100:5.1f}%)  {k}", flush=True)
        out = _orig(self, *a, **kw)
        if is_dec and _st["thread"] is not None:
            _st["stop"] = True
            _st["thread"] = None
            if _st["steps"] >= 9 and not _st["printed"]:
                _st["printed"] = True
                tot = sum(_st["counts"].values())
                print(f"[QFNMX_SAMPLER] samples={tot}", flush=True)
                for k, v in _st["counts"].most_common(30):
                    print(f"   {v:6d} ({v/max(tot,1)*100:5.1f}%)  {k}", flush=True)
        return out

    cls.forward = _wrapper


_qfnmx_install_sampler()
# =================== end QFNMX_SAMPLER ===================


# ===================== QFNMX_STAT_PROBE =====================
def _qfnmx_install_stat_probe():
    import os as _os

    if _os.environ.get("QFNMX_STAT_PROBE", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import os
    import traceback as _tb

    _orig_stat = os.stat
    _st = {"n": 0, "stacks": _col.Counter(), "on": False}

    def _stat(path, *a, **kw):
        if _st["on"]:
            _st["n"] += 1
            if _st["n"] <= 6:
                frames = _tb.extract_stack(limit=9)[:-1]
                sig = " <- ".join(
                    f"{f.filename.split('/')[-1]}:{f.lineno}({f.name})" for f in frames[-5:]
                )
                _st["stacks"][sig] += 1
        return _orig_stat(path, *a, **kw)

    os.stat = _stat

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["step"] = _st.get("step", 0) + 1
            if _st["step"] == 4:
                _st["on"] = True
                out = _orig(self, *a, **kw)
                _st["on"] = False
                print(f"[QFNMX_STAT] os.stat calls in one decode forward = {_st['n']}", flush=True)
                for k, v in _st["stacks"].most_common(6):
                    print(f"   x{v} {k}", flush=True)
                return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_stat_probe()
# =================== end QFNMX_STAT_PROBE ===================


# ===================== QFNMX_STACKCALLER =====================
def _qfnmx_install_stackcaller():
    import os as _os

    if _os.environ.get("QFNMX_STACKCALLER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import inspect
    import sys as _sys
    import traceback as _tbx

    _st = {"on": False, "n_stack": 0, "n_tb": 0, "sig": _col.Counter()}

    def _record(tag, depth=5):
        f = _sys._getframe(2)
        parts = []
        for _ in range(depth):
            if f is None:
                break
            parts.append(
                f"{f.f_code.co_filename.split('/')[-1]}:{f.f_lineno}({f.f_code.co_name})"
            )
            f = f.f_back
        _st["sig"][tag + " " + " <- ".join(parts)] += 1

    _orig_stack = inspect.stack

    def _stack(*a, **kw):
        if _st["on"]:
            _st["n_stack"] += 1
            if _st["n_stack"] <= 4000:
                _record("inspect.stack")
        return _orig_stack(*a, **kw)

    inspect.stack = _stack

    _orig_extract = _tbx.extract_stack

    def _extract(*a, **kw):
        if _st["on"]:
            _st["n_tb"] += 1
            if _st["n_tb"] <= 4000:
                _record("traceback.extract_stack")
        return _orig_extract(*a, **kw)

    _tbx.extract_stack = _extract

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["step"] = _st.get("step", 0) + 1
            if _st["step"] == 4:
                _st["on"] = True
                out = _orig(self, *a, **kw)
                _st["on"] = False
                print(
                    f"[QFNMX_STACKCALLER] inspect.stack={_st['n_stack']} traceback.extract_stack={_st['n_tb']}",
                    flush=True,
                )
                for k, v in _st["sig"].most_common(8):
                    print(f"   x{v:6d} {k[:190]}", flush=True)
                return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_stackcaller()
# =================== end QFNMX_STACKCALLER ===================


# ================= QFNMX_MUSA_POOL_INSTALL =================
try:
    from sglang.srt.musa_graph_pool import install as _qfnmx_pool_install

    _qfnmx_pool_install()
except Exception as _e_pool:  # pragma: no cover
    print(f"[QFNMX_MUSA_POOL] install skipped: {_e_pool}", flush=True)
# =============== end QFNMX_MUSA_POOL_INSTALL ===============


# ===================== QFNMX_PROF_PREFILL =====================
def _qfnmx_install_prof_prefill():
    """`QFNMX_PROF_PREFILL=1`：只 profile **一次 prefill 前向**（干净窗口）。

    为什么需要：`QFNMX_PROF` 的窗口里混着大量 decode step，kernel 占比被污染
    （例如 `_gemv` 到底属于 prefill 还是 decode 完全看不出来）。
    这里在 extend（prefill）前向开始/结束处各包一次 profiler，**stop 之后**再回放事件，
    因此 `p.events()` / 栈信息都是完整的。
    """
    import functools as _ft
    import os as _os

    if _os.environ.get("QFNMX_PROF_PREFILL", "0") != "1":
        return
    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    if cls is None:
        return
    _orig = cls.forward
    _st = {"skip": 1, "done": False}

    def _find_batch(a, kw):
        fb = kw.get("forward_batch")
        if fb is not None:
            return fb
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    def _dump(p):
        try:
            ka = p.key_averages()
            print(
                "[PROF_PREFILL] === top by DEV ===", flush=True
            )
            print(ka.table(sort_by="self_cuda_time_total", row_limit=28), flush=True)
        except Exception as e:
            print(f"[PROF_PREFILL] dev table failed: {e}", flush=True)
        try:
            kb = p.key_averages(group_by_input_shape=True)
            print("[PROF_PREFILL] === by input shape ===", flush=True)
            print(kb.table(sort_by="self_cuda_time_total", row_limit=30), flush=True)
        except Exception as e:
            print(f"[PROF_PREFILL] shape table failed: {e}", flush=True)
        keys = _os.environ.get("QFNMX_PROF_STACK_KEYS", "")
        if keys:
            want = [t for t in keys.split(",") if t]
            seen = set()
            for ev in p.events():
                try:
                    if not any(t in ev.name for t in want) or ev.name in seen:
                        continue
                    seen.add(ev.name)
                    print(
                        f"[PROF_PREFILL_STACK] {ev.name[:64]} "
                        f"cnt={ev.count} dev={ev.device_time_total/1000.0:.1f}ms",
                        flush=True,
                    )
                    for fr in (getattr(ev, "stack", None) or [])[-12:]:
                        print(f"    {fr}", flush=True)
                except Exception:
                    pass

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        if _st["done"]:
            return _orig(self, *a, **kw)
        fb = _find_batch(a, kw)
        mode = getattr(fb, "forward_mode", None)
        is_extend = bool(mode is not None and getattr(mode, "is_extend", lambda: False)())
        if not is_extend:
            return _orig(self, *a, **kw)
        if _st["skip"] > 0:
            _st["skip"] -= 1
            return _orig(self, *a, **kw)

        prof = None
        try:
            prof = _t.profiler.profile(
                activities=[
                    _t.profiler.ProfilerActivity.CPU,
                    _t.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_stack=_os.environ.get("QFNMX_PROF_STACK", "0") == "1",
            )
            prof.__enter__()
        except Exception as e:
            print(f"[PROF_PREFILL] profiler unavailable: {e}", flush=True)
            return _orig(self, *a, **kw)

        try:
            out = _orig(self, *a, **kw)
            try:
                _t.musa.synchronize()
            except Exception:
                pass
        finally:
            try:
                prof.__exit__(None, None, None)
            except Exception:
                pass
            _st["done"] = True
            _dump(prof)
        return out

    cls.forward = _wrapper


try:
    _qfnmx_install_prof_prefill()
except Exception as _e_pp:  # pragma: no cover
    print(f"[PROF_PREFILL] install skipped: {_e_pp}", flush=True)
# =============== end QFNMX_PROF_PREFILL ===============
