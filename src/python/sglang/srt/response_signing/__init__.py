"""trusted-llm-service response signing (wire protocol v0.6).

Self-contained subsystem: origin signs, relays re-sign, clients verify.
Lives under sglang.srt but depends only on the standard library + `cryptography`
(no sglang-internal imports), so it can be exercised offline without torch.

Spec: trusted-llm-service docs/protocol.md (v0.6) + docs/decisions.md (ADR-001..019).
"""

__version__ = "0.6.0"