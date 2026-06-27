"""
rswa — a from-scratch, Apple-Silicon-friendly reproduction of Reference Sliding
Window Attention (R-SWA) from Baidu's "Unlimited OCR Works" (arXiv:2606.23050).

Runs on CPU or Apple MPS; no CUDA required.

Public API (lazily imported so `python -m rswa.attention` stays clean):
    from rswa import ModelConfig, Model, KVCache, make_model, kv_bytes_per_token
"""

__version__ = "0.1.0"
__all__ = ["ModelConfig", "Model", "KVCache", "make_model", "kv_bytes_per_token"]


def __getattr__(name):
    # PEP 562 lazy export: avoids importing torch at `import rswa`, and avoids the
    # double-import warning when running `python -m rswa.attention`.
    if name in __all__:
        from . import attention
        return getattr(attention, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
