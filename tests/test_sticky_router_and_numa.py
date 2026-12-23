#!/usr/bin/env python3
"""Offline unit & loopback end-to-end tests for sticky_router.py and numa_mem_guard.py."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "common" / "deploy") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "common" / "deploy"))
if str(REPO_ROOT / "musa" / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "musa" / "tools"))

import sticky_router as sr  # noqa: E402
import numa_mem_guard as nmg  # noqa: E402


AMD_NPS4_NUMACTL = """\
available: 8 nodes (0-7)
node 0 cpus: 0 1 2 3 4 5 6 7
node 0 size: 131072 MB
node 0 free: 129000 MB
node 1 cpus: 8 9 10 11 12 13 14 15
node 1 size: 131072 MB
node 1 free: 129000 MB
node 2 cpus: 16 17 18 19 20 21 22 23
node 2 size: 131072 MB
node 2 free: 129000 MB
node 3 cpus: 24 25 26 27 28 29 30 31
node 3 size: 131072 MB
node 3 free: 129000 MB
node 4 cpus: 32 33 34 35 36 37 38 39
node 4 size: 131072 MB
node 4 free: 129000 MB
node 5 cpus: 40 41 42 43 44 45 46 47
node 5 size: 131072 MB
node 5 free: 129000 MB
node 6 cpus: 48 49 50 51 52 53 54 55
node 6 size: 131072 MB
node 6 free: 129000 MB
node 7 cpus: 56 57 58 59 60 61 62 63
node 7 size: 131072 MB
node 7 free: 129000 MB
node distances:
node   0   1   2   3   4   5   6   7
  0:  10  12  12  12  32  32  32  32
  1:  12  10  12  12  32  32  32  32
  2:  12  12  10  12  32  32  32  32
  3:  12  12  12  10  32  32  32  32
  4:  32  32  32  32  10  12  12  12
  5:  32  32  32  32  12  10  12  12
  6:  32  32  32  32  12  12  10  12
  7:  32  32  32  32  12  12  12  10
"""

INTEL_NPS1_NUMACTL = """\
available: 2 nodes (0-1)
node 0 cpus: 0 1 2 3
node 0 size: 524288 MB
node 0 free: 510000 MB
node 1 cpus: 4 5 6 7
node 1 size: 524288 MB
node 1 free: 510000 MB
node distances:
node   0   1
  0:  10  21
  1:  21  10
"""


class StickyRouterAndNumaTests(unittest.TestCase):
    def test_prefix_hash_skips_system_and_salts_tools(self) -> None:
        sys_only = {"messages": [{"role": "system", "content": "shared system prompt"}]}
        self.assertEqual(sr.extract_prefix_hashes(sys_only, "/v1/chat/completions"), [])

        req_a = {
            "messages": [
                {"role": "system", "content": "shared system prompt"},
                {"role": "user", "content": "task A"},
            ]
        }
        req_b = {
            "messages": [
                {"role": "system", "content": "shared system prompt"},
                {"role": "user", "content": "task B"},
            ]
        }
        ha = sr.extract_prefix_hashes(req_a, "/v1/chat/completions")
        hb = sr.extract_prefix_hashes(req_b, "/v1/chat/completions")
        self.assertEqual(len(ha), 1)
        self.assertEqual(len(hb), 1)
        self.assertNotEqual(ha[0], hb[0])

        req_a_tools = {**req_a, "tools": [{"type": "function", "function": {"name": "run"}}]}
        ha_tools = sr.extract_prefix_hashes(req_a_tools, "/v1/chat/completions")
        self.assertNotEqual(ha[0], ha_tools[0])

        # Multi-turn extension preserves prior prefix digest as prefix[0]
        req_a_turn2 = {
            "messages": [
                {"role": "system", "content": "shared system prompt"},
                {"role": "user", "content": "task A"},
                {"role": "assistant", "content": "reply A"},
                {"role": "user", "content": "follow-up"},
            ]
        }
        ha2 = sr.extract_prefix_hashes(req_a_turn2, "/v1/chat/completions")
        self.assertEqual(len(ha2), 3)
        self.assertEqual(ha2[0], ha[0])

        # /v1/completions (string & token ids) and /v1/responses
        comp_str = sr.extract_prefix_hashes({"prompt": "x" * 512}, "/v1/completions")
        self.assertEqual(len(comp_str), 1)
        comp_ids = sr.extract_prefix_hashes({"prompt": list(range(128))}, "/v1/completions")
        self.assertEqual(len(comp_ids), 1)
        resp_h = sr.extract_prefix_hashes(
            {"input": [{"role": "developer", "content": "sys"}, {"role": "user", "content": "hi"}]},
            "/v1/responses",
        )
        self.assertEqual(len(resp_h), 1)

    def test_sticky_routing_spread_and_skew_fallback(self) -> None:
        now = [100.0]
        router = sr.PrefixStickyRouter(
            ["127.0.0.1:31004", "127.0.0.1:31005"],
            max_entries=32,
            ttl_s=60.0,
            max_inflight=10,
            max_skew=4,
            clock=lambda: now[0],
        )

        # 8 concurrent agents sharing identical system prompt should spread 4 / 4
        leases = []
        for idx in range(8):
            payload = {
                "messages": [
                    {"role": "system", "content": "identical agent system"},
                    {"role": "user", "content": f"agent-{idx}"},
                ]
            }
            lease = router.acquire("/v1/chat/completions", payload)
            leases.append((lease, payload))
        counts = [sum(1 for l, _ in leases if l.index == b) for b in (0, 1)]
        self.assertEqual(counts, [4, 4])
        for lease, _ in leases:
            router.release(lease, success=True)

        # Follow-up turn for agent-0 hits sticky backend
        agent0_b0 = leases[0][0].backend
        follow_payload = {
            "messages": [
                {"role": "system", "content": "identical agent system"},
                {"role": "user", "content": "agent-0"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "next"},
            ]
        }
        follow_lease = router.acquire("/v1/chat/completions", follow_payload)
        self.assertEqual(follow_lease.reason, "sticky_hit")
        self.assertEqual(follow_lease.backend, agent0_b0)
        router.release(follow_lease, success=True)

        # Skew fallback when sticky backend has inflight - min_inflight >= max_skew (4)
        held = []
        for _ in range(4):
            l = router.acquire("/v1/chat/completions", follow_payload)
            held.append(l)
        # Keep sticky requests only on agent0_b0, release anything else if needed;
        # after 4 acquisitions, first 4 stay sticky on agent0_b0 (skew=4), 5th must fallback!
        self.assertTrue(all(l.backend == agent0_b0 for l in held))
        skew_lease = router.acquire("/v1/chat/completions", follow_payload)
        self.assertEqual(skew_lease.reason, "overload_fallback")
        self.assertNotEqual(skew_lease.backend, agent0_b0)
        for l in [*held, skew_lease]:
            router.release(l, success=True)

        # TTL expiration
        now[0] += 120.0
        expired_lease = router.acquire("/v1/chat/completions", follow_payload)
        self.assertEqual(expired_lease.reason, "prefix_miss")
        router.release(expired_lease, success=True)

    def test_single_flight_probe_no_thundering_herd(self) -> None:
        clock_t = [10.0]
        probe_calls = 0
        call_lock = threading.Lock()
        active_set = ["127.0.0.1:31004", "127.0.0.1:31005"]

        def fake_probe(host: str, port: int) -> tuple[bool, str]:
            nonlocal probe_calls
            addr = f"{host}:{port}"
            if addr == "127.0.0.1:31004":
                with call_lock:
                    probe_calls += 1
                time.sleep(0.04)
            return (addr in active_set, "qfn-mxfp4")

        router = sr.PrefixStickyRouter(active_set)
        probe = sr.SingleFlightHealthProbe(
            active_set,
            cache_ttl_s=2.0,
            clock=lambda: clock_t[0],
            probe_fn=fake_probe,
        )
        probe.on_topology_change(router.reset)

        # Initial warm probe
        snap0 = probe.snapshot()
        self.assertEqual(snap0["healthy_backends"], active_set)
        self.assertEqual(probe_calls, 1)

        # Advance clock past TTL and unleash 32 concurrent callers
        clock_t[0] = 20.0
        barrier = threading.Barrier(32)
        results: list[list[str]] = []
        res_lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            s = probe.snapshot()
            with res_lock:
                results.append(s["healthy_backends"])

        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker) for _ in range(32)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(results), 32)
        self.assertEqual(probe_calls, 2)  # Only 1 extra probe batch across all 32 callers!
        self.assertLess(elapsed, 0.25)

        # Topology change triggers router.reset()
        active_set[:] = ["127.0.0.1:31005"]
        clock_t[0] = 30.0
        snap2 = probe.snapshot()
        self.assertEqual(snap2["healthy_backends"], ["127.0.0.1:31005"])
        self.assertEqual(router.stats()["resets"], 1)

    def test_line_buffered_sse_rewriter_split_chunks(self) -> None:
        rewriter = sr.LineBufferedModelRewriter("upstream-model", "client-alias")
        payload = (
            b'data: {"id":"1","model":"upstream-model","choices":[{"delta":{"content":"hi"}}]}\n\n'
            b'data: {"id":"2","model": "upstream-model","choices":[]}\n\n'
            b"data: [DONE]\n\n"
        )
        # Feed 3 bytes at a time, splitting right across JSON `"model"` boundaries
        pieces = []
        for idx in range(0, len(payload), 3):
            out = rewriter.feed(payload[idx : idx + 3])
            if out:
                pieces.append(out)
        tail = rewriter.flush()
        if tail:
            pieces.append(tail)
        joined = b"".join(pieces).decode("utf-8")
        self.assertNotIn("upstream-model", joined)
        self.assertEqual(joined.count("client-alias"), 2)

    def test_e2e_loopback_streaming_and_failover(self) -> None:
        backend_hits = {"b0": 0, "b1": 0}
        hit_lock = threading.Lock()

        def make_mock_backend(name: str):
            class MockBackend(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt, *args) -> None:
                    return

                def do_GET(self) -> None:  # noqa: N802
                    if self.path == "/v1/models":
                        body = json.dumps({"object": "list", "data": [{"id": "upstream-qfn"}]}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length else b""
                    req = json.loads(raw)
                    with hit_lock:
                        backend_hits[name] += 1
                    if req.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        line1 = (
                            f'data: {{"model":"upstream-qfn","backend":"{name}","delta":"hello"}}\n\n'
                        ).encode("utf-8")
                        # Split mid-"model" across two flushes
                        self.wfile.write(line1[:18])
                        self.wfile.flush()
                        time.sleep(0.01)
                        self.wfile.write(line1[18:])
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        body = json.dumps({"model": "upstream-qfn", "backend": name}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

            return MockBackend

        b0 = ThreadingHTTPServer(("127.0.0.1", 0), make_mock_backend("b0"))
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), make_mock_backend("b1"))
        t0 = threading.Thread(target=b0.serve_forever, daemon=True)
        t1 = threading.Thread(target=b1.serve_forever, daemon=True)
        t0.start()
        t1.start()

        backends = [f"127.0.0.1:{b0.server_address[1]}", f"127.0.0.1:{b1.server_address[1]}"]
        router = sr.PrefixStickyRouter(backends, max_inflight=16, max_skew=8)
        probe = sr.SingleFlightHealthProbe(backends, cache_ttl_s=60.0)
        probe.on_topology_change(router.reset)
        handler = sr.make_router_handler(
            probe,
            router,
            api_key="test-secret",
            model_aliases=("client-alias", "upstream-qfn"),
        )
        gw = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
        tg = threading.Thread(target=gw.serve_forever, daemon=True)
        tg.start()
        gw_url = f"http://127.0.0.1:{gw.server_address[1]}"

        try:
            # 1. Unauthorized -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{gw_url}/v1/models", timeout=5)
            self.assertEqual(ctx.exception.code, 401)

            # 2. Authorized /v1/models -> 200 with alias
            req = urllib.request.Request(
                f"{gw_url}/v1/models",
                headers={"Authorization": "Bearer test-secret"},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                models_obj = json.loads(r.read())
                ids = [item["id"] for item in models_obj["data"]]
                self.assertIn("client-alias", ids)
                self.assertIn("upstream-qfn", ids)

            # 3. Turn 1 streaming SSE
            turn1_req = urllib.request.Request(
                f"{gw_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "client-alias",
                        "stream": True,
                        "messages": [{"role": "user", "content": "multi-turn session 1"}],
                    }
                ).encode("utf-8"),
                headers={
                    "Authorization": "Bearer test-secret",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(turn1_req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                first_backend = r.headers.get("X-Router-Backend")
                sse_text = r.read().decode("utf-8")
                self.assertIn('"model":"client-alias"', sse_text)
                self.assertNotIn("upstream-qfn", sse_text)

            # 4. Turn 2 stays sticky to first_backend
            turn2_req = urllib.request.Request(
                f"{gw_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "client-alias",
                        "stream": True,
                        "messages": [
                            {"role": "user", "content": "multi-turn session 1"},
                            {"role": "assistant", "content": "hello"},
                            {"role": "user", "content": "turn 2"},
                        ],
                    }
                ).encode("utf-8"),
                headers={
                    "Authorization": "Bearer test-secret",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(turn2_req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("X-Router-Backend"), first_backend)
                self.assertEqual(r.headers.get("X-Router-Reason"), "sticky_hit")

            # 5. Shut down sticky backend -> automatic failover with HTTP 200
            if first_backend == backends[0]:
                b0.shutdown()
                b0.server_close()
                surviving = backends[1]
            else:
                b1.shutdown()
                b1.server_close()
                surviving = backends[0]

            turn3_req = urllib.request.Request(
                f"{gw_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "client-alias",
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "multi-turn session 1"},
                            {"role": "assistant", "content": "hello"},
                            {"role": "user", "content": "turn 2"},
                        ],
                    }
                ).encode("utf-8"),
                headers={
                    "Authorization": "Bearer test-secret",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(turn3_req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("X-Router-Backend"), surviving)

            # Verify router stats & /health -> 200 while surviving backend up
            stats_req = urllib.request.Request(
                f"{gw_url}/router/stats",
                headers={"Authorization": "Bearer test-secret"},
            )
            with urllib.request.urlopen(stats_req, timeout=5) as r:
                st = json.loads(r.read())
                self.assertGreaterEqual(st["router"]["hits"], 1)
                self.assertGreaterEqual(st["router"]["resets"], 1)

            with urllib.request.urlopen(f"{gw_url}/health", timeout=5) as r:
                self.assertEqual(r.status, 200)

            # 6. Shut down surviving backend -> /health returns 503
            if surviving == backends[0]:
                b0.shutdown()
                b0.server_close()
            else:
                b1.shutdown()
                b1.server_close()
            probe.invalidate()
            with self.assertRaises(urllib.error.HTTPError) as ctx503:
                urllib.request.urlopen(f"{gw_url}/health", timeout=5)
            self.assertEqual(ctx503.exception.code, 503)
        finally:
            gw.shutdown()
            gw.server_close()
            for srv in (b0, b1):
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass

    def test_numa_mem_guard_intel_nps1_and_amd_nps4(self) -> None:
        intel_topo = nmg.parse_numactl_hardware(INTEL_NPS1_NUMACTL)
        self.assertEqual(nmg.detect_socket_groups(intel_topo), [[0], [1]])
        res_intel = nmg.InstanceMemBudget(
            instance_name="intel-tp4-a",
            numa_nodes=(0,),
            planned_weights_gib=189.0,
            planned_kv_offload_gib=200.0,
            process_overhead_gib=24.0,
            min_headroom_gib=64.0,
            policy="auto",
        ).evaluate(intel_topo)
        self.assertEqual(res_intel.policy_used, "membind")
        self.assertEqual(res_intel.numactl_cmd_prefix, ["numactl", "--cpunodebind=0", "--membind=0"])

        amd_topo = nmg.parse_numactl_hardware(AMD_NPS4_NUMACTL)
        self.assertEqual(nmg.detect_socket_groups(amd_topo), [[0, 1, 2, 3], [4, 5, 6, 7]])

        # Explicit single-node membind on NPS4 128GiB node must fail loudly
        with self.assertRaises(ValueError) as ctx_oom:
            nmg.InstanceMemBudget(
                instance_name="amd-nps4-oom",
                numa_nodes=(0,),
                planned_weights_gib=189.0,
                planned_kv_offload_gib=200.0,
                process_overhead_gib=24.0,
                min_headroom_gib=32.0,
                policy="membind",
            ).evaluate(amd_topo)
        self.assertIn("interleave=0,1,2,3", str(ctx_oom.exception))

        # Auto policy expands single node 0 -> full socket 0 [0,1,2,3] with interleave
        res_amd = nmg.InstanceMemBudget(
            instance_name="amd-nps4-auto",
            numa_nodes=(0,),
            planned_weights_gib=189.0,
            planned_kv_offload_gib=200.0,
            process_overhead_gib=24.0,
            min_headroom_gib=32.0,
            policy="auto",
        ).evaluate(amd_topo)
        self.assertEqual(res_amd.policy_used, "interleave")
        self.assertEqual(res_amd.selected_nodes, (0, 1, 2, 3))
        self.assertEqual(
            res_amd.numactl_cmd_prefix,
            ["numactl", "--cpunodebind=0,1,2,3", "--interleave=0,1,2,3"],
        )

        # Insufficient total socket RAM raises clear headroom deficit error
        with self.assertRaises(ValueError) as ctx_deficit:
            nmg.InstanceMemBudget(
                instance_name="amd-overcommit",
                numa_nodes=(0,),
                planned_weights_gib=300.0,
                planned_kv_offload_gib=250.0,
                process_overhead_gib=24.0,
                min_headroom_gib=32.0,
                policy="auto",
            ).evaluate(amd_topo)
        self.assertIn("headroom", str(ctx_deficit.exception))

        # Live local CLI --inspect --json
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "musa" / "tools" / "numa_mem_guard.py"), "--inspect", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertIn("socket_groups", parsed)
        self.assertGreater(parsed["total_gib"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
