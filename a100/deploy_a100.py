#!/usr/bin/env python3
"""deploy_a100.py — Sync local a100/ SSOT to the A100 server incrementally.

Local /root/lvllm/repos/xiaotu-sglang/a100/ is the Single Source of Truth.
This script computes local sha256 checksums, compares them against the A100
server via a single SSH call, streams only changed/missing files via tar,
installs runtime modules into ~/lvllm/xiaotu-sglang/sglang/python/sglang/,
and optionally applies/checks the idempotent SGLang source patches.

Usage:
  python3 a100/deploy_a100.py                 # sync changed files
  python3 a100/deploy_a100.py --apply-patches # sync + apply SGLang patches
  python3 a100/deploy_a100.py --check         # verify 0 drift + patches [skip]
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
SSH_CFG = os.environ.get("A100_SSH_CFG", "/root/lvllm/tmp/sshcfg")
SSH_HOST = os.environ.get("A100_SSH_HOST", "gpu")
REMOTE_BASE = os.environ.get("A100_REMOTE_BASE", "~/lvllm/xiaotu-sglang")
REMOTE_SGLANG_PY = f"{REMOTE_BASE}/sglang/python/sglang"

# Runtime files copied from a100/ into the remote SGLang tree as well.
SGLANG_FILE_MAP = {
    "cuda_hybrid_moe.py": "srt/layers/moe/cuda_hybrid_moe.py",
    "dspark_adaptive.py": "srt/speculative/dspark_components/dspark_adaptive.py",
    "sm80_mxfp4_bf16.cu": "srt/layers/moe/sm80_mxfp4_bf16.cu",
    "sm80_mxfp4_ops.py": "srt/layers/moe/sm80_mxfp4_ops.py",
    "sm80_qwen4_kernels.cu": "srt/layers/sm80_qwen4_kernels.cu",
    "sm80_qwen4_opt.py": "srt/layers/sm80_qwen4_opt.py",
    "sm80_sparse_mla.py": "kernels/ops/attention/sm80_sparse_mla.py",
}

REPO_ROOT = HERE.parent

# Trusted-llm-service sglang-tree source additions synced into the remote SGLang
# tree. These live under the local repo's src/python/sglang tree (not a100/).
# Each spec maps a local path (file or dir, relative to the repo root) to its
# remote path relative to sglang/python/sglang. Dir specs are walked; subdir
# names in `dir_excludes` (union SKIP_NAMES) are skipped.
SGLANG_SOURCE_SYNC = [
    {
        "local": "src/python/sglang/srt/response_signing",
        "remote": "srt/response_signing",
        "dir_excludes": {"tests", "vectors"},
    },
    {
        "local": "src/python/sglang/srt/entrypoints/openai/llm_signing_hook.py",
        "remote": "srt/entrypoints/openai/llm_signing_hook.py",
    },
]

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

    # Sync trusted-llm-service sglang-tree source additions (the response_signing
    # port layer + the serving hook). They live under src/python/sglang, not a100/.
    for spec in SGLANG_SOURCE_SYNC:
        local = REPO_ROOT / spec["local"]
        remote_sub = spec["remote"]
        if local.is_dir():
            excludes = set(spec.get("dir_excludes", ())) | SKIP_NAMES
            for root, dirs, files in os.walk(local):
                dirs[:] = sorted(d for d in dirs if d not in excludes)
                for fn in sorted(files):
                    if fn.endswith(SKIP_SUFFIXES) or ".bak_" in fn:
                        continue
                    p = Path(root) / fn
                    if p.is_symlink():
                        continue
                    sub = p.relative_to(local).parent.as_posix()
                    remote_rel = f"sglang/python/sglang/{remote_sub}"
                    if sub != ".":
                        remote_rel += f"/{sub}"
                    remote_rel += f"/{fn}"
                    entries.append(
                        (remote_rel, p, hashlib.sha256(p.read_bytes()).hexdigest())
                    )
        elif local.is_file():
            entries.append(
                (
                    f"sglang/python/sglang/{remote_sub}",
                    local,
                    hashlib.sha256(local.read_bytes()).hexdigest(),
                )
            )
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
