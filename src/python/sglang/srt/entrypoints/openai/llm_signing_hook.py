"""Trusted-llm-service origin response-signing hook for the OpenAI server.

This module holds the sglang-specific glue for M1 (origin response signing):
config lookup, request-body capture, wire serialization, and response
construction. It is deliberately kept OUT of ``serving_chat.py`` (so the patch
there is a one-line call) and OUT of the pure ``response_signing`` port layer
(which must not import sglang).

``serving_chat.py`` calls :func:`sign_non_streaming_chat_response` once per
non-streaming chat completion. The hook:

* returns the response **byte-identical** when ``--enable-response-signing`` is
  off (the default) — a strict no-op regression path;
* otherwise signs the exact wire bytes and returns an ``SGLangORJSONResponse``
  carrying the ``X-LLM-Signature`` header. The response body is never modified
  (ADR-008 / plan G22 byte-level sealing);
* when ``--signing-body-envelope`` is also set (v0.7 / ADR-020), the signed
  envelope is additionally embedded as the body's top-level ``llm_signature``
  member — the only channel that survives a re-serializing gateway such as
  LiteLLM, which drops upstream response headers. Pair with
  ``--signing-hash-mode jcs`` so the seal survives the hop.

Any signing failure is logged and degrades to an unsigned response; signing must
never break the response path.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Header names mirror response_signing.origin (kept literal here so this module
# has no hard import-time dependency on the port layer's constants).
_SIGNATURE_HEADER = "X-LLM-Signature"
_NONCE_HEADER = "X-LLM-Nonce"
_REQUEST_DIGEST_HEADER = "X-LLM-Request-Digest"

# Body channel (v0.7 / ADR-020): the signed envelope is embedded as the
# top-level ``llm_signature`` member of the response body. Mirrors
# response_signing.sealing.LLM_SIGNATURE_MEMBER.
_BODY_SIGNATURE_MEMBER = "llm_signature"


def _to_plain_dict(obj):
    """Convert a response object to plain JSON-ready builtins.

    The OpenAI responses this hook signs are pydantic ``BaseModel`` instances
    (``ChatCompletionResponse``), not msgspec structs: ``msgspec_to_builtins``
    is a pass-through for them and ``orjson.dumps`` then raises
    ``Type is not JSON serializable``. Pydantic models also carry
    ``@model_serializer(mode="wrap")`` hooks that drop ``None`` fields (e.g.
    ``sglext``), so ``model_dump()`` — not a field walk — is the correct
    conversion: it is what ``ORJSONResponse`` ends up serializing anyway.

    msgspec structs are still handled for forward compatibility.
    """
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        return model_dump()
    from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

    return msgspec_to_builtins(obj)


async def sign_non_streaming_chat_response(response, request, raw_request):
    """Sign a non-streaming chat response, or return it unchanged.

    Returns an ``SGLangORJSONResponse`` with the ``X-LLM-Signature`` header when
    signing is enabled; otherwise returns ``response`` untouched. ``request`` is
    the ``ChatCompletionRequest`` (for the served model id) and ``raw_request``
    is the FastAPI ``Request`` (for binding headers + the raw request body).
    """
    try:
        from sglang.srt.runtime_context import get_serving

        cfg = get_serving()
        if not getattr(cfg, "enable_response_signing", False):
            return response
        key_path = getattr(cfg, "signing_key", None)
        if not key_path:
            logger.warning(
                "enable_response_signing is set but --signing-key is missing; "
                "returning an unsigned response"
            )
            return response

        from sglang.srt.response_signing import origin
        from sglang.srt.utils.json_response import (
            SGLangORJSONResponse,
            dumps_json,
        )
        from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

        # Request binding: the origin signs over the bytes it actually received.
        request_body = await raw_request.body()
        # Wire serialization: sign exactly the bytes that will go on the wire.
        body_dict = _to_plain_dict(response)
        body_bytes = dumps_json(body_dict)

        with open(key_path, "rb") as fh:
            key_pem = fh.read()

        conf = origin.OriginSigningConfig.from_pem(
            key_pem=key_pem,
            key_id=origin.derive_key_id(key_pem),
            deployment_id=getattr(cfg, "signing_deployment_id", None)
            or "unknown-deployment",
            model=getattr(cfg, "signing_model_id", None) or request.model,
            # v0.7 hash_mode (§5.2): "bytes" (default) or "jcs". A relayed
            # origin must use "jcs" so its seal survives a re-serializing
            # gateway (LiteLLM reorders keys / injects fields).
            hash_mode=getattr(cfg, "signing_hash_mode", None) or "bytes",
            # Robust for the demo: mint a nonce / derive the digest when the
            # client does not send binding headers (the e2e client does send
            # them, in which case they are echoed verbatim).
            generate_nonce_if_missing=True,
            derive_digest_if_missing=True,
        )
        binding = origin.resolve_request_binding(
            nonce_header=raw_request.headers.get(_NONCE_HEADER),
            digest_header=raw_request.headers.get(_REQUEST_DIGEST_HEADER),
            request_body=request_body,
            config=conf,
        )
        # Sign once; the same envelope feeds both delivery channels.
        signed_envelope = origin.sign_origin_response_envelope(
            binding=binding, response_body=body_bytes, config=conf
        )
        header_value = origin.encode_header(signed_envelope)

        # Body channel (v0.7 / ADR-020): gateways such as LiteLLM drop upstream
        # response headers, so the only channel that survives a relay hop is the
        # body's top-level llm_signature member. Enable with
        # --signing-body-envelope when this origin will be relayed. response_hash
        # already covers the content WITHOUT this member (§5.2), so a verifier
        # recomputes it after stripping. Requires hash_mode="jcs" for a relayed
        # origin: the gateway re-serializes, so a byte seal would not survive.
        if bool(getattr(cfg, "signing_body_envelope", False)):
            body_dict = {**body_dict, _BODY_SIGNATURE_MEMBER: signed_envelope}

        # Re-rendering body_dict through SGLangORJSONResponse uses the same
        # deterministic dumps_json options, so the bytes on the wire equal the
        # signed bytes (header channel) / content anchor (jcs body channel).
        return SGLangORJSONResponse(
            content=body_dict, headers={_SIGNATURE_HEADER: header_value}
        )
    except Exception as exc:  # signing must never break the response path
        logger.warning("llm response signing failed (returning unsigned): %s", exc)
        return response