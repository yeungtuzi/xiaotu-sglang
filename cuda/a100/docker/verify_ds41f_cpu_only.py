#!/usr/bin/env python3
"""Comprehensive zero-GPU verification for xiaotu-sglang CUDA A100 Docker image.

Verifies against the real DeepSeek-V4.1-Flash-1214 checkpoint (read-only) with
NO GPU devices attached and capped CPU threads so it never interferes with live prod.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

MODEL_DIR = Path(os.environ.get("VERIFY_MODEL_DIR", "/models/DeepSeek-V4.1-Flash-1214"))
EDIT_PATH = Path(os.environ.get("VERIFY_EDIT_PATH", "/models/DeepSeek-V4.1-Flash-1214.edit.safetensors"))
SEED_PATH = Path(os.environ.get("VERIFY_SEED_PATH", "/data/expert_pin_freq_1214.bin"))
XTS_BASE = Path(os.environ.get("XTS_REMOTE_BASE", "/home/user/lvllm/xiaotu-sglang"))
SGL_ROOT = XTS_BASE / "sglang" / "python" / "sglang"

_E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _banner(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def check_zero_gpu() -> None:
    _banner("1. Zero-GPU Isolation Check")
    devs = sorted(glob.glob("/dev/nvidia*"))
    assert not devs, f"Expected zero /dev/nvidia* devices, got: {devs}"
    import torch

    assert not torch.cuda.is_available(), "torch.cuda.is_available() must be False"
    print(f"OK: /dev/nvidia*=[] torch={torch.__version__} cuda_available=False")


def check_toolchain_and_patches() -> None:
    _banner("2. Toolchain, site-packages .pth & Patcher 119/119 Check")
    for tool in ("gcc", "g++", "g++-11", "nvcc", "numactl", "curl"):
        p = shutil.which(tool)
        assert p is not None, f"Missing tool in PATH: {tool}"
        print(f"  tool {tool}: {p}")

    # Verify g++-11 compiles & links a minimal C++17 binary (Triton/JIT readiness)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "t.cpp"
        out = Path(td) / "t"
        src.write_text("#include <iostream>\nint main(){std::cout<<42;return 0;}\n")
        subprocess.run(["g++-11", "-std=c++17", str(src), "-o", str(out)], check=True)
        res = subprocess.run([str(out)], check=True, capture_output=True, text=True)
        assert res.stdout.strip() == "42"
    print("  g++-11 compile/run check: OK")

    # Verify zero stale host editable .pth files remain
    sp_dirs = [p for p in sys.path if p.endswith("site-packages") and Path(p).is_dir()]
    stale = []
    for sp in sp_dirs:
        for pth in Path(sp).glob("*.pth"):
            if "vllm" in pth.name.lower() or "xiaotu" in pth.name.lower():
                stale.append(str(pth))
    assert not stale, f"Found stale editable .pth files: {stale}"
    print("  site-packages stale editable .pth: none")

    # Verify patcher --check reports all [skip]
    proc = subprocess.run(
        [sys.executable, str(XTS_BASE / "a100" / "patch_sglang_a100.py"), "--sglang-root", str(SGL_ROOT), "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    skip_cnt = sum(1 for ln in lines if ln.startswith("[skip]"))
    assert skip_cnt == len(lines) and skip_cnt >= 115, f"Unexpected patch check: {skip_cnt}/{len(lines)}\n{proc.stdout}"
    print(f"  patch_sglang_a100.py --check: {skip_cnt}/{len(lines)} [skip]")


def check_so_and_imports() -> None:
    _banner("3. Native .so ldd & Full SGLang / Extension Imports")
    sos = sorted(glob.glob(str(XTS_BASE / "xiaotu_moe_zen4/xiaotu_moe/build/*.so")))
    sos += sorted(glob.glob(str(XTS_BASE / "sm80_mxfp4_ext/*.so")))
    sos += sorted(glob.glob(str(XTS_BASE / "sm80_qwen4_ext/*.so")))
    sos += sorted(glob.glob(str(XTS_BASE / "sm80_tiered_kv_ext/*.so")))
    assert len(sos) == 8, f"Expected 8 prebuilt .so files (4 xiaotu_moe + 1 mxfp4 + 1 qwen4 + 2 tiered_kv), got {sos}"
    for so in sos:
        out = subprocess.run(["ldd", so], capture_output=True, text=True, check=True).stdout
        missing = [ln.strip() for ln in out.splitlines() if "not found" in ln]
        assert not missing, f"Missing shared libs for {so}: {missing}"
        print(f"  ldd OK: {Path(so).name}")

    import torch, triton, sgl_kernel, flashinfer, tilelang, xgrammar, compressed_tensors, transformers, safetensors
    import xiaotu_moe
    import sglang.launch_server
    import sglang.srt.entrypoints.http_server
    import sglang.srt.models.deepseek_v4
    import sglang.srt.layers.moe.cuda_hybrid_moe as chm
    from sglang.srt.layers.moe import sm80_mxfp4_ops
    from sglang.srt.layers import sm80_qwen4_opt
    from sglang.kernels.ops.attention import tiered_sparse_kv as tsk
    from sglang.srt.speculative.dspark_components import (
        dspark_adaptive,
        dspark_draft_lmhead,
        dspark_recall,
        dspark_superblock,
    )

    assert "/xiaotu_moe_zen4/" in xiaotu_moe.__file__, xiaotu_moe.__file__
    assert hasattr(xiaotu_moe, "MOE_MXFP4")
    t0 = time.monotonic()
    m1 = sm80_mxfp4_ops.load_sm80_mxfp4_ext()
    m2 = sm80_qwen4_opt.load_sm80_qwen4_ext()
    m3 = tsk.load_cpu_tiered_kv_ext(required=True)
    dt_ms = (time.monotonic() - t0) * 1000.0
    print(f"  imports OK: torch={torch.__version__} triton={triton.__version__} sgl_kernel={sgl_kernel.__version__} flashinfer={flashinfer.__version__} tilelang={tilelang.__version__}")
    print(f"  xiaotu_moe={xiaotu_moe.__file__} variant={getattr(xiaotu_moe, '__variant__', None)}")
    print(f"  prebuilt exts loaded in {dt_ms:.1f} ms: {Path(m1.__file__).name}, {Path(m2.__file__).name}, {Path(m3.__file__).name}")
    assert m1 is not None and m2 is not None and m3 is not None
    assert hasattr(chm, "_load_xtup_seed_table_with_counts")
    assert all(m is not None for m in (dspark_adaptive, dspark_draft_lmhead, dspark_recall, dspark_superblock))


def check_cli_and_model_config() -> None:
    _banner("4. Production CLI / ServerArgs / ModelConfig / ModelRegistry")
    ep = subprocess.run(
        ["/usr/local/bin/xiaotu-entrypoint.sh", "ds41f", "--dry-run-args"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "XTS_MODEL_PATH": str(MODEL_DIR), "XTS_API_KEY_FILE": "/nonexistent"},
    )
    assert "MODE=ds41f" in ep.stdout and "--speculative-algorithm DSPARK" in ep.stdout
    assert "XTS_DSPARK_SUPERBLOCK=1" in ep.stdout and "XTS_DSPARK_ADAPTIVE_CONFIG=" in ep.stdout
    assert "XTS_TIERED_KV=1" in ep.stdout and "XTS_TIERED_KV_LOGICAL_TOKENS=4194304" in ep.stdout
    assert "XTS_TIERED_KV_GPU_HOT_TOKENS=131072" in ep.stdout and "--context-length 1048576" in ep.stdout
    assert "--max-total-tokens 4194304" in ep.stdout and "--swa-prefix-tails 2" in ep.stdout
    print("  entrypoint.sh ds41f --dry-run-args: OK")

    ep_q = subprocess.run(
        ["/usr/local/bin/xiaotu-entrypoint.sh", "qwen4", "--dry-run-args"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "XTS_API_KEY_FILE": "/nonexistent"},
    )
    assert "MODE=qwen4" in ep_q.stdout and "XTS_TIERED_KV=1" in ep_q.stdout
    assert "XTS_QSA_INDEXER_KV_DTYPE=fp8_e4m3" in ep_q.stdout and "XTS_TIERED_KV_GPU_HOT_TOKENS=655360" in ep_q.stdout
    assert "--context-length 1048576" in ep_q.stdout and "--max-total-tokens 8388608" in ep_q.stdout
    assert "--max-running-requests 8" in ep_q.stdout and "--max-mamba-cache-size 40" in ep_q.stdout
    print("  entrypoint.sh qwen4 --dry-run-args: OK")

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.server_args import prepare_server_args

    argv = [
        "--model-path", str(MODEL_DIR),
        "--served-model-name", "DeepSeek-V4.1-Flash",
        "--host", "0.0.0.0",
        "--port", "8700",
        "--tp-size", "2",
        "--trust-remote-code",
        "--cuda-graph-backend-prefill", "disabled",
        "--enable-decoder-swa-bounded-replay",
        "--reasoning-parser", "deepseek-v41",
        "--tool-call-parser", "deepseekv41",
        "--context-length", "524288",
        "--max-running-requests", "16",
        "--swa-prefix-tails", "2",
        "--chunked-prefill-size", "8192",
        "--disable-custom-all-reduce",
        "--mem-fraction-static", "0.83",
        "--cuda-graph-max-bs-decode", "16",
        "--prefill-decode-interval", "16",
        "--speculative-algorithm", "DSPARK",
        "--speculative-dspark-block-size", "5",
        "--enable-cache-report",
        "--weight-loader-drop-cache-after-load",
    ]
    sa = prepare_server_args(argv)
    assert sa.tp_size == 2 and sa.context_length == 524288 and sa.speculative_algorithm == "DSPARK"
    mc = ModelConfig.from_server_args(sa)
    arch = mc.hf_config.architectures[0]
    assert arch in ("DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"), mc.hf_config.architectures
    assert mc.num_hidden_layers == 40, mc.num_hidden_layers
    assert mc.vocab_size == 129280, mc.vocab_size
    assert mc.hidden_size == 5120, mc.hidden_size
    assert arch in ModelRegistry.models, f"{arch} missing from ModelRegistry"
    cls = ModelRegistry._try_load_model_cls(arch)
    assert cls is not None
    print(f"  ServerArgs & ModelConfig OK: arch={mc.hf_config.architectures} layers={mc.num_hidden_layers} H={mc.hidden_size} V={mc.vocab_size} cls={cls}")


def check_tokenizer_encoding_parsers_and_assets() -> None:
    _banner("5. DS4.1-Flash-1214 Tokenizer, Encoding, Parsers, Index, Edit, XTUP & Adaptive JSON")
    from transformers import AutoTokenizer
    from safetensors import safe_open
    import torch
    from sglang.srt.entrypoints.openai import encoding_dsv41
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    import sglang.srt.layers.moe.cuda_hybrid_moe as chm
    from sglang.srt.speculative.dspark_components.dspark_adaptive import AdaptiveDSparkPolicy

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Return <｜end▁of▁sentence｜> literally."},
    ]
    prompt = encoding_dsv41.encode_messages(msgs, thinking_mode="thinking")
    ids = encoding_dsv41.tokenize_prompt(prompt, tok)
    assert len(ids) > 5 and all(0 <= i < 129280 for i in ids), f"Bad token ids: {ids[:20]}"
    print(f"  tokenizer + encoding_dsv41 OK: encoded_len={len(ids)} max_id={max(ids)}")

    rp = ReasoningParser("deepseek-v41", stream_reasoning=False)
    assert rp is not None
    fcp = FunctionCallParser([], "deepseekv41")
    assert fcp is not None
    print("  reasoning/tool parsers (deepseek-v41 / deepseekv41): OK")

    # Index & shard presence + header metadata validation (zero full tensor load!)
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    assert len(shards) == 48, f"Expected 48 shards, got {len(shards)}"
    missing_shards = [s for s in shards if not (MODEL_DIR / s).is_file()]
    assert not missing_shards, f"Missing shards: {missing_shards}"
    for l in range(40):
        assert f"layers.{l}.ffn.experts.0.w1.weight" in wm
        assert f"layers.{l}.ffn.experts.383.w2.scale" in wm
    for m in range(3):
        assert f"mtp.{m}.attn.wq_a.weight" in wm
    assert "head.weight" in wm and "embed.weight" in wm
    assert any(".engram.embed.weight" in k for k in wm)
    print(f"  index & 48 shards OK: tensors={len(wm)} target_layers=40 experts/layer=384 mtp_layers=3")

    # Rank-2 edit file validation
    if EDIT_PATH.is_file():
        with safe_open(str(EDIT_PATH), framework="pt", device="cpu") as f:
            ekeys = list(f.keys())
            assert ekeys, "Empty edit safetensors"
            for k in ekeys:
                t = f.get_tensor(k)
                assert torch.isfinite(t).all(), f"Non-finite value in {k}"
        print(f"  edit safetensors OK: {EDIT_PATH.name} keys={len(ekeys)}")
    else:
        print(f"  edit safetensors skipped (not mounted): {EDIT_PATH}")

    # XTUP seed table + water-filling planner + adaptive DSPARK config
    seeds, counts = chm._load_xtup_seed_table_with_counts(str(SEED_PATH), 384)
    assert seeds is not None and len(seeds) == 40, f"Bad XTUP seeds: {None if seeds is None else len(seeds)}"
    dummy_layers = [SimpleNamespace(layer_id=i) for i in range(40)]
    plan = chm._plan_per_layer_hot_slots(dummy_layers, 1280, counts, 384)
    assert len(plan) == 40 and sum(plan) == 1280
    print(f"  XTUP seed + planner OK: layers={len(seeds)} counts_present={counts is not None} plan_sum={sum(plan)} range=[{min(plan)},{max(plan)}]")

    pol = AdaptiveDSparkPolicy.from_json_file(str(XTS_BASE / "a100" / "ds41f_a100_adaptive_dspark.json"))
    d1 = pol.select(bs=1, max_k=5)
    d8 = pol.select(bs=8, max_k=5)
    print(
        f"  adaptive DSPARK policy OK: bs=1->(k={d1.verify_tokens_per_req},bypass={d1.bypass_draft}) "
        f"bs=8->(k={d8.verify_tokens_per_req},bypass={d8.bypass_draft})"
    )


def _mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids, wts, swiglu_limit=10.0):
    import torch
    import torch.nn.functional as F

    lut = torch.tensor(_E2M1, dtype=torch.float32)
    T, H = x.shape
    E, two_i, _ = w13_u8.shape
    I = two_i // 2
    out = torch.zeros((T, H), dtype=torch.float32)
    xf = x.float()
    for e in range(E):
        mask = ids == e
        if not mask.any():
            continue
        t_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        b13 = w13_u8[e]
        w13_q = torch.stack([lut[(b13 & 0xF).long()], lut[((b13 >> 4) & 0xF).long()]], dim=-1).reshape(2 * I, H)
        sc13 = torch.exp2(s13_u8[e].float() - 127.0).repeat_interleave(32, dim=1)[:, :H]
        b2 = w2_u8[e]
        w2_q = torch.stack([lut[(b2 & 0xF).long()], lut[((b2 >> 4) & 0xF).long()]], dim=-1).reshape(H, I)
        sc2 = torch.exp2(s2_u8[e].float() - 127.0).repeat_interleave(32, dim=1)[:, :I]
        mm = xf[t_idx] @ (w13_q * sc13).t()
        gate, up = mm[:, :I], mm[:, I:]
        if swiglu_limit and swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        y = ((F.silu(gate) * up) @ (w2_q * sc2).t()) * wts[t_idx, k_idx].float().unsqueeze(-1)
        out.index_add_(0, t_idx, y)
    return out.to(x.dtype)


def check_real_weight_cpu_moe_forward() -> None:
    _banner("6. Real DS4.1-Flash-1214 Experts -> xiaotu_moe.MOE_MXFP4 CPU Forward (Zero GPU)")
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    import xiaotu_moe as xm

    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shard_name = wm["layers.0.ffn.experts.0.w1.weight"]
    E = 8
    K = 6
    with safe_open(str(MODEL_DIR / shard_name), framework="pt", device="cpu") as f:
        w1_list, s1_list, w3_list, s3_list, w2_list, s2_list = [], [], [], [], [], []
        for e in range(E):
            p = f"layers.0.ffn.experts.{e}"
            w1_list.append(f.get_tensor(f"{p}.w1.weight").view(torch.uint8))
            s1_list.append(f.get_tensor(f"{p}.w1.scale").view(torch.uint8))
            w3_list.append(f.get_tensor(f"{p}.w3.weight").view(torch.uint8))
            s3_list.append(f.get_tensor(f"{p}.w3.scale").view(torch.uint8))
            w2_list.append(f.get_tensor(f"{p}.w2.weight").view(torch.uint8))
            s2_list.append(f.get_tensor(f"{p}.w2.scale").view(torch.uint8))

    w13 = torch.stack([torch.cat([a, b], dim=0) for a, b in zip(w1_list, w3_list)], dim=0).contiguous()
    s13 = torch.stack([torch.cat([a, b], dim=0) for a, b in zip(s1_list, s3_list)], dim=0).contiguous()
    w2 = torch.stack(w2_list, dim=0).contiguous()
    s2 = torch.stack(s2_list, dim=0).contiguous()
    _, two_i, h_half = w13.shape
    I = two_i // 2
    H = h_half * 2
    print(f"  loaded {E} real experts from {shard_name}: w13={tuple(w13.shape)} s13={tuple(s13.shape)} w2={tuple(w2.shape)} s2={tuple(s2.shape)} H={H} I={I}")

    cfg = xm.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.gpu_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 16
    cfg.max_num_seqs = 8
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 640
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0
    cfg.int8_activation = 1

    eng = xm.MOE_MXFP4(cfg, w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr(), 0, 0)
    torch.manual_seed(42)
    for T in (1, 4):
        x = (torch.randn((T, H), dtype=torch.bfloat16) * 0.1).contiguous()
        ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)], dim=0).to(torch.int32).contiguous()
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32), dim=-1).contiguous()
        out_f32 = torch.zeros((T, H), dtype=torch.float32).contiguous()
        t0 = time.monotonic()
        eng.cpu_prefill_ptrs(
            T,
            K,
            ids.data_ptr(),
            wts.data_ptr(),
            x.data_ptr(),
            out_f32.data_ptr(),
        )
        dt_ms = (time.monotonic() - t0) * 1000.0
        ref = _mxfp4_ref(x, w13, s13, w2, s2, ids.long(), wts, swiglu_limit=10.0).float()
        assert torch.isfinite(out_f32).all(), f"Non-finite output for T={T}"
        cos = float(F.cosine_similarity(out_f32.reshape(1, -1), ref.reshape(1, -1)).item())
        max_abs = float((out_f32 - ref).abs().max().item())
        print(f"  cpu_prefill_ptrs T={T}: dt={dt_ms:.2f}ms cos={cos:.6f} max_abs={max_abs:.5f}")
        assert cos > 0.995, f"Low cosine similarity for T={T}: {cos}"


def check_tiered_sparse_kv_unit_tests() -> None:
    _banner("7. TieredSparseKV Unit Tests (DS41F 4x1M & Qwen4 8x1M, Zero GPU)")
    test_file = XTS_BASE / "a100" / "test_tiered_sparse_kv_unit.py"
    assert test_file.is_file(), f"Missing unit test: {test_file}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-s", str(test_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
        raise AssertionError(f"TieredSparseKV pytest failed (rc={proc.returncode})")


def main() -> int:
    check_zero_gpu()
    check_toolchain_and_patches()
    check_so_and_imports()
    check_cli_and_model_config()
    check_tokenizer_encoding_parsers_and_assets()
    check_real_weight_cpu_moe_forward()
    check_tiered_sparse_kv_unit_tests()
    print("\nALL_ZERO_GPU_DS41F_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
