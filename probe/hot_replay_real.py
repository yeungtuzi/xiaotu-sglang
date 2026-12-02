"""One run answers both questions: real hit rate AND real GPU decode speed.

Replays the captured routing dump (XTU-RDUMP: real decode routing from the service) into
per-layer hot pools, with a production-sized KV cache resident, and measures only the GPU
segment - no CPU engine, no accuracy goal (the user's instruction).

Protocol
  * the first 60% of a layer's records build that layer's hot table (top-N by frequency);
    the last 40% are replayed, so the reported hit rate is out-of-sample rather than
    self-fulfilling;
  * a pair is a hit when its expert sits in the pool, and only hits are sent to the GPU
    (that is precisely what the hybrid path would compute there);
  * timing uses torch.musa.synchronize(): an event wait after XTS_HOT_NOSTREAM measures
    enqueue time, not completion, which is what invalidated the earlier 137 us number.

Outputs per mode (fp8 slots 35.4 MB, packed slots 17.7 MB):
  hit rate, per-layer GPU time, effective bandwidth over the bytes actually read, and the
  extrapolated 40-layer step time.
"""
import os
import sys
import time
from collections import Counter, defaultdict

import torch

sys.path.insert(0, "/h/sglang-qsa/python")
sys.path.insert(0, "/h/probe")
import hot_expert_pool as hep
import expert_profile as ep

H, I, E = 5120, 2304, 384
LAYERS = 40
SLOTS = int(os.environ.get("PROBE_SLOTS", "16"))
CAP_P = int(os.environ.get("PROBE_CAP_P", "24"))
KV_GIB = float(os.environ.get("PROBE_KV_GIB", "20"))
DUMP = os.environ.get("PROBE_DUMP", "/h/probe/route_ds41f.bin.pid43138")


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    recs, nlayers = ep.read_dump(DUMP)
    by_layer = defaultdict(list)
    for layer, ts, ids in recs:
        by_layer[layer].append((ts, ids))
    print(f"dump: {len(recs)} records over {len(by_layer)} layers (reader reports {nlayers})",
          flush=True)

    tables, replayed = {}, {}
    for layer, rows in by_layer.items():
        rows.sort(key=lambda r: r[0])
        cut = max(1, int(len(rows) * 0.6))
        cnt = Counter()
        for _ts, ids in rows[:cut]:
            cnt.update(ids)
        tables[layer] = [e for e, _ in cnt.most_common(SLOTS)]
        replayed[layer] = rows[cut:] or rows[-1:]

    kv = torch.empty(int(KV_GIB * (1 << 30) // 2), dtype=torch.bfloat16, device=dev)
    kv.narrow(0, 0, 1 << 20).zero_()
    print(f"KV resident {KV_GIB:.0f} GiB, free {torch.musa.mem_get_info()[0] / (1 << 30):.1f} GiB",
          flush=True)

    g = torch.Generator(device="cpu").manual_seed(0)
    w13 = torch.randint(0, 256, (SLOTS, 2 * I, H // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (SLOTS, H, I // 2), dtype=torch.uint8, generator=g)
    s13 = torch.full((SLOTS, 2 * I, H // 32), 127, dtype=torch.uint8)
    s2 = torch.full((SLOTS, H, I // 32), 127, dtype=torch.uint8)

    # The pool indexes its CPU weight array by expert id, so the replay works in a
    # compacted id space: table entry i becomes expert i, and every miss maps to the
    # sentinel slot SLOTS which is never seeded. Hit structure is unchanged.
    E2 = SLOTS + 1
    remap = {layer: {e: i for i, e in enumerate(tables[layer])} for layer in tables}
    for mode in ("fp8", "packed"):
        pools = {}
        for layer in sorted(tables):
            pools[layer] = hep.LayerHotPool(
                layer_id=layer, num_experts=E2, num_slots=SLOTS, H=H, I=I, device=dev,
                w13_cpu=w13, w2_cpu=w2, s13_u8_cpu=s13, s2_u8_cpu=s2,
                seed_experts=list(range(SLOTS)), seed_prior=1, packed=(mode == "packed"))
        slot_bytes = (2 * I * H // 2 + H * I // 2) * (1 if mode == "packed" else 2)

        pairs = hits = 0
        by_layer_us = defaultdict(float)
        by_layer_calls = defaultdict(int)
        by_layer_p = defaultdict(int)
        t_all = time.perf_counter()
        for layer in sorted(replayed):
            pool = pools[layer]
            X = torch.randn(16, H, generator=g).to(torch.bfloat16).to(dev)
            for _ts, ids in replayed[layer][:40]:
                # dedup: the engine computes each distinct resident expert once per step
                seen = {}
                for e in ids:
                    pairs += 1
                    cid = remap[layer].get(e, SLOTS)
                    if cid >= E2:
                        continue
                    s_ = pool.slot_of_expert[cid]
                    if s_ >= 0:
                        hits += 1
                        seen[s_] = seen.get(s_, 0) + 1
                pair_slots = sorted(seen)[:CAP_P]
                P = len(pair_slots)
                if P == 0:
                    continue
                toks = [i % 16 for i in range(P)]
                wts = [seen[s_] / sum(seen.values()) for s_ in pair_slots]
                torch.musa.synchronize()
                t0 = time.perf_counter()
                hep.launch_gpu_hot_experts(pool, X, toks, pair_slots, wts, T=16)
                torch.musa.synchronize()
                dt = (time.perf_counter() - t0) * 1e6
                by_layer_us[layer] += dt
                by_layer_calls[layer] += 1
                by_layer_p[layer] += P
        total_us = (time.perf_counter() - t_all) * 1e6

        avg_layer = sum(by_layer_us.values()) / max(1, len(by_layer_us))
        avg_p = sum(by_layer_p.values()) / max(1, sum(by_layer_calls.values()))
        eff_gbs = avg_p * slot_bytes / avg_layer * 1e3 / 1e3 if avg_layer else 0
        print(f"\n== {mode}: slots={SLOTS} slot_bytes={slot_bytes / 1e6:.1f} MB", flush=True)
        print(f"   hit rate {hits}/{pairs} = {hits / max(1, pairs) * 100:.1f}%", flush=True)
        print(f"   avg layer GPU {avg_layer:7.1f} us at {avg_p:4.1f} hit pairs "
              f"-> {avg_p * slot_bytes / 1e6 / (avg_layer / 1e6):6.0f} GB/s", flush=True)
        print(f"   extrapolated 40-layer GPU step {avg_layer * LAYERS / 1000:6.2f} ms", flush=True)
        del pools
        torch.musa.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
