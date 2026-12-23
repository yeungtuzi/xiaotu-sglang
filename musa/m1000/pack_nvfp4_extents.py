#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B-NVFP4 routed experts into 4 KiB-aligned binary layer extent files (XTN4 v1).

Reads ``model.safetensors.index.json`` layer by layer without modifying the source checkpoint
and writes ``layer-{lid:02d}.bin`` + ``manifest.json`` into ``--out-dir`` so runtime M1000
paging can issue parallel ``O_DIRECT`` ``preadv`` reads per expert slot.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

ALIGN_BYTES = 4096
MAGIC = "XTN4"
FORMAT_VERSION = 1


def align_up(value: int, align: int = ALIGN_BYTES) -> int:
    return ((value + align - 1) // align) * align


@dataclass(frozen=True)
class Nvfp4ExtentLayout:
    hidden_size: int
    intermediate_size: int
    group_size: int
    align_bytes: int
    w13_offset: int
    w13_bytes: int
    w2_offset: int
    w2_bytes: int
    s13_offset: int
    s13_bytes: int
    s2_offset: int
    s2_bytes: int
    gs13_offset: int
    gs13_bytes: int
    gs2_offset: int
    gs2_bytes: int
    raw_bytes: int
    stride_bytes: int


def compute_nvfp4_extent_layout(
    hidden_size: int,
    intermediate_size: int,
    group_size: int = 16,
    align_bytes: int = ALIGN_BYTES,
) -> Nvfp4ExtentLayout:
    """Compute contiguous, 4 KiB-aligned per-expert NVFP4 extent offsets."""
    H = int(hidden_size)
    I = int(intermediate_size)
    gs = int(group_size)
    if H <= 0 or I <= 0 or gs <= 0 or (H % 32) != 0 or (I % 32) != 0 or (H % gs) != 0 or (I % gs) != 0:
        raise ValueError(f"Incompatible NVFP4 dims: H={H}, I={I}, group_size={gs}")

    off = 0
    w13_offset = off
    w13_bytes = (2 * I) * (H // 2)
    off += w13_bytes

    w2_offset = off
    w2_bytes = H * (I // 2)
    off += w2_bytes

    s13_offset = off
    s13_bytes = (2 * I) * (H // gs)
    off += s13_bytes

    s2_offset = off
    s2_bytes = H * (I // gs)
    off += s2_bytes

    gs13_offset = off
    gs13_bytes = 8  # float32 [gs_gate, gs_up]
    off += gs13_bytes

    gs2_offset = off
    gs2_bytes = 4  # float32 gs_down
    off += gs2_bytes

    raw_bytes = off
    stride_bytes = align_up(raw_bytes, align_bytes)
    return Nvfp4ExtentLayout(
        hidden_size=H,
        intermediate_size=I,
        group_size=gs,
        align_bytes=int(align_bytes),
        w13_offset=w13_offset,
        w13_bytes=w13_bytes,
        w2_offset=w2_offset,
        w2_bytes=w2_bytes,
        s13_offset=s13_offset,
        s13_bytes=s13_bytes,
        s2_offset=s2_offset,
        s2_bytes=s2_bytes,
        gs13_offset=gs13_offset,
        gs13_bytes=gs13_bytes,
        gs2_offset=gs2_offset,
        gs2_bytes=gs2_bytes,
        raw_bytes=raw_bytes,
        stride_bytes=stride_bytes,
    )


def _tensor_raw_bytes(t) -> bytes:
    """Return raw little-endian bytes for bytes/memoryview or uint8/float8_e4m3fn/float32 tensors."""
    if isinstance(t, (bytes, bytearray, memoryview)):
        return bytes(t)
    import torch

    t_c = t.detach().cpu().contiguous()
    if t_c.element_size() == 1 and t_c.dtype != torch.uint8:
        t_c = t_c.view(torch.uint8)
    return t_c.numpy().tobytes()


def encode_expert_record(
    layout: Nvfp4ExtentLayout,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    gate_s: torch.Tensor,
    up_s: torch.Tensor,
    down_s: torch.Tensor,
    gate_gs: float,
    up_gs: float,
    down_gs: float,
    out_buf: Optional[bytearray] = None,
) -> bytearray:
    """Serialize one expert's tensors into a 4 KiB-aligned extent record."""
    buf = out_buf if out_buf is not None else bytearray(layout.stride_bytes)
    if len(buf) != layout.stride_bytes:
        raise ValueError(f"Expected buffer len {layout.stride_bytes}, got {len(buf)}")

    w13_half = layout.w13_bytes // 2
    s13_half = layout.s13_bytes // 2

    gw_b = _tensor_raw_bytes(gate_w)
    uw_b = _tensor_raw_bytes(up_w)
    dw_b = _tensor_raw_bytes(down_w)
    gs_b = _tensor_raw_bytes(gate_s)
    us_b = _tensor_raw_bytes(up_s)
    ds_b = _tensor_raw_bytes(down_s)

    if len(gw_b) != w13_half or len(uw_b) != w13_half:
        raise ValueError(f"Unexpected w13 size: gate={len(gw_b)} up={len(uw_b)} expect={w13_half}")
    if len(dw_b) != layout.w2_bytes:
        raise ValueError(f"Unexpected w2 size: {len(dw_b)} expect={layout.w2_bytes}")
    if len(gs_b) != s13_half or len(us_b) != s13_half:
        raise ValueError(f"Unexpected s13 size: gate={len(gs_b)} up={len(us_b)} expect={s13_half}")
    if len(ds_b) != layout.s2_bytes:
        raise ValueError(f"Unexpected s2 size: {len(ds_b)} expect={layout.s2_bytes}")

    buf[layout.w13_offset : layout.w13_offset + w13_half] = gw_b
    buf[layout.w13_offset + w13_half : layout.w13_offset + layout.w13_bytes] = uw_b
    buf[layout.w2_offset : layout.w2_offset + layout.w2_bytes] = dw_b
    buf[layout.s13_offset : layout.s13_offset + s13_half] = gs_b
    buf[layout.s13_offset + s13_half : layout.s13_offset + layout.s13_bytes] = us_b
    buf[layout.s2_offset : layout.s2_offset + layout.s2_bytes] = ds_b
    struct.pack_into("<3f", buf, layout.gs13_offset, float(gate_gs), float(up_gs), float(down_gs))
    pad_start = layout.raw_bytes
    if pad_start < layout.stride_bytes:
        buf[pad_start : layout.stride_bytes] = b"\x00" * (layout.stride_bytes - pad_start)
    return buf


def fast_edge_sha256(path: Path, edge_bytes: int = 65536) -> Tuple[int, str]:
    """Compute fast integrity digest over file size + first 64 KiB + last 64 KiB."""
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    with open(path, "rb") as f:
        head = f.read(min(edge_bytes, size))
        h.update(head)
        if size > edge_bytes:
            f.seek(max(edge_bytes, size - edge_bytes))
            h.update(f.read(edge_bytes))
    return size, h.hexdigest()


def _detect_expert_prefix(weight_map: Dict[str, str]) -> Tuple[str, int, int]:
    """Detect prefix format (`model.language_model.layers` vs `model.layers`), n_layers, n_experts."""
    layers = set()
    experts = set()
    prefix_root = None
    for k in weight_map:
        if ".mlp.experts." not in k:
            continue
        head, tail = k.split(".mlp.experts.", 1)
        if ".layers." not in head:
            continue
        root, lid_s = head.rsplit(".layers.", 1)
        if prefix_root is None:
            prefix_root = root
        layers.add(int(lid_s))
        exp_s = tail.split(".", 1)[0]
        if exp_s.isdigit():
            experts.add(int(exp_s))
    if prefix_root is None or not layers or not experts:
        raise ValueError("No routed .mlp.experts. weights found in model.safetensors.index.json")
    return prefix_root, max(layers) + 1, max(experts) + 1


def _load_model_dims(model_dir: Path) -> Tuple[int, int, int, int, int]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    qcfg_path = model_dir / "hf_quant_config.json"
    group_size = 16
    if qcfg_path.is_file():
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        for grp in (qcfg.get("config_groups") or {}).values():
            w = grp.get("weights", grp) if isinstance(grp, dict) else {}
            if isinstance(w, dict) and w.get("num_bits") == 4 and w.get("group_size"):
                group_size = int(w["group_size"])
                break
    return (
        int(tcfg["num_hidden_layers"]),
        int(tcfg["num_experts"]),
        int(tcfg["hidden_size"]),
        int(tcfg["moe_intermediate_size"]),
        group_size,
    )


def _expert_keys(prefix_root: str, layer_id: int, expert_id: int) -> Tuple[str, ...]:
    base = f"{prefix_root}.layers.{layer_id}.mlp.experts.{expert_id}"
    return (
        f"{base}.gate_proj.weight",
        f"{base}.up_proj.weight",
        f"{base}.down_proj.weight",
        f"{base}.gate_proj.weight_scale",
        f"{base}.up_proj.weight_scale",
        f"{base}.down_proj.weight_scale",
        f"{base}.gate_proj.weight_scale_2",
        f"{base}.up_proj.weight_scale_2",
        f"{base}.down_proj.weight_scale_2",
    )


def _read_expert_from_shards(
    handles: Dict[str, object],
    weight_map: Dict[str, str],
    prefix_root: str,
    layer_id: int,
    expert_id: int,
):
    keys = _expert_keys(prefix_root, layer_id, expert_id)
    tensors = [handles[weight_map[k]].get_tensor(k) for k in keys]
    return (
        tensors[0],
        tensors[1],
        tensors[2],
        tensors[3],
        tensors[4],
        tensors[5],
        float(tensors[6].item()),
        float(tensors[7].item()),
        float(tensors[8].item()),
    )


def _drop_os_cache(path: Path) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def pack_layers(
    model_dir: Path,
    out_dir: Path,
    layers: Optional[Sequence[int]] = None,
    *,
    drop_cache: bool = True,
) -> dict:
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index_data["weight_map"]
    prefix_root, idx_layers, idx_experts = _detect_expert_prefix(weight_map)
    cfg_layers, cfg_experts, H, I, group_size = _load_model_dims(model_dir)
    n_layers = max(cfg_layers, idx_layers)
    n_experts = min(cfg_experts, idx_experts)
    layout = compute_nvfp4_extent_layout(H, I, group_size=group_size, align_bytes=ALIGN_BYTES)

    target_layers = list(range(n_layers)) if layers is None else [int(l) for l in layers]
    out_dir.mkdir(parents=True, exist_ok=True)
    record_buf = bytearray(layout.stride_bytes)
    layer_entries: Dict[str, dict] = {}
    t_start = time.perf_counter()

    for lid in target_layers:
        if not 0 <= lid < n_layers:
            raise ValueError(f"Layer id {lid} out of range [0, {n_layers})")
        t_layer0 = time.perf_counter()
        needed_shards = sorted(
            {
                weight_map[k]
                for e in range(n_experts)
                for k in _expert_keys(prefix_root, lid, e)
            }
        )
        out_file = out_dir / f"layer-{lid:02d}.bin"
        tmp_file = out_dir / f"layer-{lid:02d}.bin.tmp"

        with ExitStack() as stack, open(tmp_file, "wb") as wf:
            handles = {
                sh: stack.enter_context(safe_open(str(model_dir / sh), framework="pt", device="cpu"))
                for sh in needed_shards
            }
            for e in range(n_experts):
                gw, uw, dw, gs, us, ds, g_gs, u_gs, d_gs = _read_expert_from_shards(
                    handles, weight_map, prefix_root, lid, e
                )
                encode_expert_record(layout, gw, uw, dw, gs, us, ds, g_gs, u_gs, d_gs, out_buf=record_buf)
                wf.write(record_buf)
            wf.flush()
            os.fsync(wf.fileno())
        os.replace(tmp_file, out_file)

        file_bytes, edge_sha = fast_edge_sha256(out_file)
        expect_bytes = n_experts * layout.stride_bytes
        if file_bytes != expect_bytes:
            raise RuntimeError(f"{out_file}: size mismatch got={file_bytes} want={expect_bytes}")
        layer_entries[str(lid)] = {
            "layer_id": lid,
            "file": out_file.name,
            "file_bytes": file_bytes,
            "edge_sha256": edge_sha,
        }
        dt_l = time.perf_counter() - t_layer0
        print(
            f"[pack] layer {lid:02d}/{n_layers - 1:02d}: {n_experts} experts -> "
            f"{out_file.name} ({file_bytes / (1 << 20):.1f} MiB) in {dt_l:.2f}s",
            flush=True,
        )
        if drop_cache:
            _drop_os_cache(out_file)
            for sh in needed_shards:
                _drop_os_cache(model_dir / sh)

    manifest = {
        "magic": MAGIC,
        "version": FORMAT_VERSION,
        "source_model_dir": str(model_dir),
        "expert_prefix": prefix_root,
        "num_layers_total": n_layers,
        "num_experts": n_experts,
        "layout": asdict(layout),
        "layers": layer_entries,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pack_runtime_s": round(time.perf_counter() - t_start, 2),
    }
    tmp_manifest = out_dir / "manifest.json.tmp"
    manifest_path = out_dir / "manifest.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def verify_packed_extents(
    model_dir: Path,
    out_dir: Path,
    sample_count: int = 16,
) -> int:
    """Spot-check `sample_count` (layer, expert) records byte-for-byte against safetensors."""
    from safetensors import safe_open

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("magic") != MAGIC or manifest.get("version") != FORMAT_VERSION:
        raise ValueError("Invalid manifest magic/version")

    layout_d = manifest["layout"]
    layout = Nvfp4ExtentLayout(**layout_d)
    prefix_root = manifest["expert_prefix"]
    n_experts = int(manifest["num_experts"])
    index_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index_data["weight_map"]

    avail_layers = sorted(int(k) for k in manifest["layers"].keys())
    if not avail_layers:
        raise ValueError("No packed layers in manifest")

    samples: List[Tuple[int, int]] = []
    step_e = max(1, (n_experts * len(avail_layers)) // max(1, sample_count))
    for i in range(sample_count):
        idx = (i * step_e + i * 7) % (len(avail_layers) * n_experts)
        lid = avail_layers[idx // n_experts]
        eid = idx % n_experts
        samples.append((lid, eid))

    ref_buf = bytearray(layout.stride_bytes)
    shard_cache: Dict[str, object] = {}
    with ExitStack() as stack:
        for lid, eid in samples:
            entry = manifest["layers"][str(lid)]
            bin_path = out_dir / entry["file"]
            expected_size, expected_sha = fast_edge_sha256(bin_path)
            if expected_size != entry["file_bytes"] or expected_sha != entry["edge_sha256"]:
                raise AssertionError(f"Layer {lid} fast digest mismatch")

            needed = {weight_map[k] for k in _expert_keys(prefix_root, lid, eid)}
            for sh in needed:
                if sh not in shard_cache:
                    shard_cache[sh] = stack.enter_context(
                        safe_open(str(model_dir / sh), framework="pt", device="cpu")
                    )

            gw, uw, dw, gs, us, ds, g_gs, u_gs, d_gs = _read_expert_from_shards(
                shard_cache, weight_map, prefix_root, lid, eid
            )
            encode_expert_record(layout, gw, uw, dw, gs, us, ds, g_gs, u_gs, d_gs, out_buf=ref_buf)

            with open(bin_path, "rb") as rf:
                rf.seek(eid * layout.stride_bytes)
                got = rf.read(layout.stride_bytes)
            if got != bytes(ref_buf):
                raise AssertionError(f"Byte mismatch at layer={lid}, expert={eid}")

    print(f"[verify] {len(samples)}/{len(samples)} (layer, expert) records matched safetensors with 0-byte diff")
    return len(samples)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pack Qwen4 NVFP4 experts into 4 KiB-aligned extent files.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/home/lf/models/Qwen4-35B-A3B-NVFP4"),
        help="Read-only source HF checkpoint directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/lf/models/Qwen4-35B-A3B-NVFP4-extents"),
        help="Destination directory for XTN4 layer-*.bin files and manifest.json",
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="'all' or comma-separated layer IDs (e.g. '0,1')",
    )
    parser.add_argument(
        "--verify",
        type=int,
        default=16,
        help="Number of random-strided (layer, expert) records to byte-verify (0 to skip)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing packed directory against --model-dir",
    )
    args = parser.parse_args(argv)

    if not args.verify_only:
        sel_layers = None if args.layers.strip().lower() == "all" else [int(x) for x in args.layers.split(",") if x.strip()]
        manifest = pack_layers(args.model_dir, args.out_dir, layers=sel_layers)
        print(
            f"[pack] COMPLETE: {len(manifest['layers'])} layers, stride={manifest['layout']['stride_bytes']} B "
            f"({manifest['pack_runtime_s']}s) -> {args.out_dir}"
        )

    if args.verify > 0:
        verify_packed_extents(args.model_dir, args.out_dir, sample_count=args.verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
