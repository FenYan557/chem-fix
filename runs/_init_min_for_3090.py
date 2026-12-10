"""Minimal package marker for data-side (torch-free) use on the 3090 box.

The full demol/__init__.py imports torch-dependent modules (model/trainer);
data-only machines use this stripped init. Do NOT deploy this to GPU/training
checkouts — the real __init__.py is the package's public API surface.
"""
