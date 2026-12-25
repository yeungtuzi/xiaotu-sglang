#!/usr/bin/env python3
"""deploy_a100.py — Sync local cuda/a100/ SSOT to the A100 server incrementally.

Local /root/lvllm/repos/xiaotu-sglang/cuda/a100/ is the Single Source of Truth.
This script computes local sha256 checksums, compares them against the A100
server via a single SSH call, streams only changed/missing files via tar,
installs runtime modules into ~/lvllm/xiaotu-sglang/sglang/python/sglang/,
and optionally applies/checks the idempotent SGLang source patches.

Usage:
  python3 cuda/a100/deploy_a100.py                 # sync changed files
  python3 cuda/a100/deploy_a100.py --apply-patches # sync + apply SGLang patches
  python3 cuda/a100/deploy_a100.py --check         # verify 0 drift + patches [skip]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SSH_CFG = os.environ.get("A100_SSH_CFG", "/root/lvllm/tmp/sshcfg")
SSH_HOST = os.environ.get("A100_SSH_HOST", "gpu")
REMOTE_BASE = os.environ.get("A100_REMOTE_BASE", "~/lvllm/xiaotu-sglang")
REMOTE_SGLANG_PY = f"{REMOTE_BASE}/sglang/python/sglang"

# Cross-platform encoding SSOT files synced over SSH alongside cuda/a100/.
# Remote destination layout (a100/, tools/, src/python/...) is preserved verbatim
# so remote systemd service ~/lvllm/xiaotu-sglang/a100/launch_a100_ds41f.sh stays intact.
COMMON_DEPLOY_TARGETS = (
    (
        "src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py",
        REPO_ROOT / "musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py",
    ),
    (
        "sglang/python/sglang/srt/entrypoints/openai/encoding_dsv41.py",
        REPO_ROOT / "musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py",
    ),
    (
        "tools/patch_dsv41_encoding_1214.py",
        REPO_ROOT / "common/patches/patch_dsv41_encoding_1214.py",
    ),
    (
        "tools/patch_qwen4_serving_chat.py",
        REPO_ROOT / "common/patches/patch_qwen4_serving_chat.py",
    ),
    (
        "tools/patch_dsv41_output_edit.py",
        REPO_ROOT / "common/patches/patch_dsv41_output_edit.py",
    ),
    (
        "tools/patch_drop_cache_default.py",
        REPO_ROOT / "common/patches/patch_drop_cache_default.py",
    ),
)

# Runtime files copied from a100/ into the remote SGLang tree as well.
SGLANG_FILE_MAP = {
    "cuda_hybrid_moe.py": "srt/layers/moe/cuda_hybrid_moe.py",
    "dspark_adaptive.py": "srt/speculative/dspark_components/dspark_adaptive.py",
    "dspark_draft_lmhead.py": "srt/speculative/dspark_components/dspark_draft_lmhead.py",
    "dspark_recall.py": "srt/speculative/dspark_components/dspark_recall.py",
    "dspark_superblock.py": "srt/speculative/dspark_components/dspark_superblock.py",
    "sm80_mxfp4_bf16.cu": "srt/layers/moe/sm80_mxfp4_bf16.cu",
    "sm80_mxfp4_ops.py": "srt/layers/moe/sm80_mxfp4_ops.py",
    "sm80_qwen4_kernels.cu": "srt/layers/sm80_qwen4_kernels.cu",
    "sm80_qwen4_opt.py": "srt/layers/sm80_qwen4_opt.py",
    "sm80_sparse_mla.py": "kernels/ops/attention/sm80_sparse_mla.py",
    "tiered_sparse_kv.py": "kernels/ops/attention/tiered_sparse_kv.py",
    "sm80_tiered_kv_kernels.cu": "kernels/ops/attention/sm80_tiered_kv_kernels.cu",
    "cpu_tiered_kv_gather.cpp": "kernels/ops/attention/cpu_tiered_kv_gather.cpp",
}

SKIP_NAMES = {"__pycache__", ".DS_Store"}
SKIP_SUFFIXES = (".pyc", ".pyo", ".log")


def _ssh_cmd(remote_cmd: str, input_bytes: bytes | None = None, timeout: int = 90):
    cmd = ["ssh", "-F", SSH_CFG, SSH_HOST, remote_cmd]
    return subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def collect_local_files() -> list[tuple[str, Path, str]]:
    """Return list of (remote_rel_path, local_path, sha256) to track."""
    entries: list[tuple[str, Path, str]] = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_NAMES)
        for fn in sorted(files):
            if fn.endswith(SKIP_SUFFIXES) or ".bak_" in fn:
                continue
            p = Path(root) / fn
            if p.is_symlink():
                continue
            rel_a100 = p.relative_to(HERE).as_posix()
            data = p.read_bytes()
            h = hashlib.sha256(data).hexdigest()
            entries.append((f"a100/{rel_a100}", p, h))
            if rel_a100 in SGLANG_FILE_MAP:
                entries.append(
                    (f"sglang/python/sglang/{SGLANG_FILE_MAP[rel_a100]}", p, h)
                )
    for rel_remote, local_path in COMMON_DEPLOY_TARGETS:
        if local_path.is_file():
            h = hashlib.sha256(local_path.read_bytes()).hexdigest()
            entries.append((rel_remote, local_path, h))
    return entries


def query_remote_sha(rels: list[str]) -> dict[str, str]:
    quoted = " ".join(shlex.quote(r) for r in rels)
    cmd = (
        f"cd {REMOTE_BASE} 2>/dev/null || exit 0; "
        f"sha256sum -- {quoted} 2>/dev/null || true"
    )
    res = _ssh_cmd(cmd)
    if res.returncode != 0 and not res.stdout:
        raise RuntimeError(
            f"SSH sha256 query failed (rc={res.returncode}): {res.stderr.decode()}"
        )
    out: dict[str, str] = {}
    for line in res.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].strip()] = parts[0]
    return out


def stream_files(to_push: list[tuple[str, Path, str]]) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, local_path, _ in to_push:
            ti = tf.gettarinfo(str(local_path), arcname=rel)
            with local_path.open("rb") as f:
                tf.addfile(ti, f)
    cmd = f"mkdir -p {REMOTE_BASE} && tar -xzf - -C {REMOTE_BASE}"
    res = _ssh_cmd(cmd, input_bytes=buf.getvalue(), timeout=90)
    if res.returncode != 0:
        raise RuntimeError(
            f"Remote tar extract failed (rc={res.returncode}): {res.stderr.decode()}"
        )


def run_remote_patcher(check_only: bool) -> int:
    flag = "--check" if check_only else ""
    cmd = (
        f"~/anaconda3/envs/xiaotu-sglang/bin/python "
        f"{REMOTE_BASE}/a100/patch_sglang_a100.py {flag} "
        f"--sglang-root {REMOTE_SGLANG_PY}"
    )
    res = _ssh_cmd(cmd, timeout=90)
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify zero drift and patches")
    ap.add_argument(
        "--apply-patches",
        action="store_true",
        help="Run patch_sglang_a100.py after syncing",
    )
    args = ap.parse_args(argv)

    entries = collect_local_files()
    remote_sha = query_remote_sha([r for r, _, _ in entries])
    diff = [(r, p, h) for r, p, h in entries if remote_sha.get(r) != h]

    if not diff:
        print(f"deploy_a100: in sync ({len(entries)} targets)")
    else:
        print(f"deploy_a100: {len(diff)}/{len(entries)} targets need update:")
        for rel, _, _ in diff[:20]:
            status = "MISSING" if rel not in remote_sha else remote_sha[rel][:8]
            print(f"  {rel:<68s} remote={status}")
        if args.check:
            return 1
        stream_files(diff)
        print(f"deploy_a100: synced {len(diff)} targets")

    if args.check or args.apply_patches:
        has_patcher = any(r == "a100/patch_sglang_a100.py" for r, _, _ in entries)
        if not has_patcher:
            if args.apply_patches:
                print("deploy_a100: patch_sglang_a100.py not present yet", file=sys.stderr)
                return 1
            return 0
        rc = run_remote_patcher(check_only=args.check)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
