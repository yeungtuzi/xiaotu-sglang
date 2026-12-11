#!/usr/bin/env python3
"""Idempotent patcher for QSAMTPSharedSparseIndices + qsa_ring_stride fixes."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys


DEFAULT_ROOT = pathlib.Path("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang")
BACKUP_SUFFIX = ".bak_pre_qsa_mtp_fix"


META_OLD = '''def qsa_ring_stride(compress_ratio: int) -> int:
    """Slots per request in the pending-group ring.

    The stride must exceed one group: a speculative verify forward stores its
    whole draft window into the ring BEFORE compressing the boundary group, so
    under a ``% ratio`` stride the window's later rows clobber the still
    needed members of that group (same class of bug DSWA fixed as
    ``ring_stride = window + max_spec_steps``). A stride of ``2 * ratio``
    keeps one full group plus one speculation window apart. The STRIDE (not
    just the base) must change: under ``% ratio`` positions p and p+ratio
    always alias. Request slot 0 stays the inert dump; ring rows
    [0, stride) belong to it and are never allocated.
    """
    return 2 * compress_ratio'''

META_NEW = '''def qsa_ring_stride(compress_ratio: int) -> int:
    """Slots per request in the pending-group ring.

    The stride must exceed one boundary group tail plus one verify window: a
    speculative verify forward stores its whole draft window into the ring
    BEFORE compressing boundary groups, spanning up to
    ``draft_tokens + (compress_ratio - 1)`` live positions when
    ``base % compress_ratio == compress_ratio - 1``. With ``3 * compress_ratio``
    (12 for ratio=4), ``stride >= draft_tokens + compress_ratio - 1`` holds for
    all ``draft_tokens <= 2 * compress_ratio + 1 = 9`` (``K <= 8``). Request slot 0
    stays the inert dump; ring rows [0, stride) belong to it and are never
    allocated.
    """
    return 3 * compress_ratio'''


IMP_OLD = '''from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
)'''

IMP_NEW = '''from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
    qsa_ring_stride,
)'''


CLASS_OLD = '''class QSAMTPSharedSparseIndices:
    """Draft-extend top-k reused by one MTP iteration's decode steps,
    causally valid because a draft moves at most speculative_num_steps positions.
    Row ``num_requests`` is the trash row for padded/degenerate requests."""

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus a tail of positions drafted since the capture;
        tail slots past current_position hold -1, which downstream drops."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        out[:, out.shape[1] - self.tail_width :] = torch.where(valid, tail, -1).to(
            out.dtype
        )
        return out'''

CLASS_NEW = '''class QSAMTPSharedSparseIndices:
    """Draft-extend top-k reused by one MTP iteration's decode steps,
    causally valid because a draft moves at most speculative_num_steps positions.
    Row ``num_requests`` is the trash row for padded/degenerate requests."""

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set,
        # while unused trailing slots hold -1 so downstream compacts only valid entries.
        self.indices = torch.full(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.indices[:, :, 0] = 0
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self.valid_count = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device, dtype=torch.int64)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        captured = topk_indices.to(self.indices.dtype)
        captured_lens_i32 = captured_lens.to(torch.int32)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, captured
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens_i32)
        valid_counts = (
            (captured >= 0) & (captured < captured_lens_i32.to(captured.dtype).unsqueeze(1))
        ).sum(dim=-1, dtype=torch.int32)
        self.valid_count[slot].index_copy_(0, rows, valid_counts)

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus a left-packed tail of positions drafted since
        capture; tail slots past current_position hold -1 and sit immediately
        after the captured valid prefix without leaving -1 gaps."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        base = self.captured_len[slot, rows].to(torch.int64)
        insert_pos = (
            self.valid_count[slot, rows]
            .to(torch.int64)
            .clamp(max=out.shape[1] - self.tail_width)
        )
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        tail_vals = torch.where(valid, tail, -1).to(out.dtype)
        dst_cols = insert_pos.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        out.scatter_(1, dst_cols, tail_vals)
        return out'''


REQ_OLD = '''        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        if draft_tokens > 2 * self.compress_ratio:
            # The pending-group ring strides 2*ratio positions (see
            # qsa_ring_stride): one full group plus one speculation window
            # never alias, so a verify window up to 2*ratio cannot clobber a
            # member still needed by this forward's compression. A wider
            # window could wrap onto one.
            raise NotImplementedError(
                "Qwen QSA requires speculative_num_draft_tokens <= 2 * the QSA "
                f"compress ratio ({2 * self.compress_ratio}): the pending "
                f"index-key ring holds one group plus a speculation window;"
                f" got {draft_tokens}"
            )'''

REQ_NEW = '''        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        max_draft_tokens = qsa_ring_stride(self.compress_ratio) - self.compress_ratio + 1
        if draft_tokens > max_draft_tokens:
            # The pending-group ring strides 3*ratio positions (see
            # qsa_ring_stride): a boundary group's (ratio - 1) prior members
            # plus a verify window up to (2*ratio + 1) never alias. A wider
            # window could wrap onto a needed group member.
            raise NotImplementedError(
                "Qwen QSA requires speculative_num_draft_tokens <= "
                f"{max_draft_tokens} (qsa_ring_stride({self.compress_ratio}) - "
                f"{self.compress_ratio} + 1): got {draft_tokens}"
            )'''


PATCHES = [
    ("srt/layers/attention/qsa/metadata.py", [(META_OLD, META_NEW)]),
    (
        "srt/layers/attention/qwen_sparse_attn_backend.py",
        [(IMP_OLD, IMP_NEW), (CLASS_OLD, CLASS_NEW), (REQ_OLD, REQ_NEW)],
    ),
]


def check_file(path: pathlib.Path, replacements: list[tuple[str, str]]) -> str:
    txt = path.read_text(encoding="utf-8")
    states = []
    for idx, (old, new) in enumerate(replacements):
        has_new = new in txt
        has_old = old in txt
        if has_new and not has_old:
            states.append("patched")
        elif has_old and not has_new:
            states.append("unpatched")
        else:
            raise RuntimeError(
                f"{path} hunk#{idx}: ambiguous state has_old={has_old} has_new={has_new}"
            )
    if all(s == "patched" for s in states):
        return "patched"
    if all(s == "unpatched" for s in states):
        return "unpatched"
    return f"partial:{states}"


def apply_file(path: pathlib.Path, replacements: list[tuple[str, str]]) -> str:
    state = check_file(path, replacements)
    if state == "patched":
        return "already_patched"
    if state != "unpatched":
        raise RuntimeError(f"Refusing to patch {path} in state {state}")
    bak = path.with_name(path.name + BACKUP_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)
    txt = path.read_text(encoding="utf-8")
    for old, new in replacements:
        assert txt.count(old) == 1
        txt = txt.replace(old, new, 1)
    path.write_text(txt, encoding="utf-8")
    assert check_file(path, replacements) == "patched"
    return "patched"


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--sglang-root", type=pathlib.Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    ok = True
    for rel, repls in PATCHES:
        p = args.sglang_root / rel
        if not p.exists():
            print(f"[ERROR] missing {p}", file=sys.stderr)
            return 2
        if args.check:
            st = check_file(p, repls)
            print(f"[CHECK] {rel}: {st}")
            if st != "patched":
                ok = False
        else:
            res = apply_file(p, repls)
            print(f"[APPLY] {rel}: {res}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
