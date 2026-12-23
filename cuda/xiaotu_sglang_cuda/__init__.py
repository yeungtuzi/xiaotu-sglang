"""Namespace package for xiaotu-sglang NVIDIA CUDA extensions (SM80/SM110/SM120).

Hardware-specific stacks currently live in ``cuda/a100/``, ``cuda/sm120/``,
and ``cuda/thor/``; this package anchors PEP 621 packaging and future
``sglang.srt.plugins`` registration for SGLang v1.0+.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
