"""已搬迁：轨道 B 实现移到独立包 ``goten.track``（demol 只留轨道 A + 共享
基建）。本模块仅为旧导入路径保留的兼容垫片，新代码请写
``from goten.track import ...``。
"""

from goten.track import (  # noqa: F401
    GotenTrack,
    GotenTrackConfig,
    _fresh_backbone,
    _import_gotennet,
    build_goten_track,
    vendor_importable,
)

__all__ = [
    "GotenTrack",
    "GotenTrackConfig",
    "build_goten_track",
    "vendor_importable",
]
