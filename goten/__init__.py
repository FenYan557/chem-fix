"""goten —— 轨道 B（GotenNet 闭环修正栈）独立包。

与轨道 A（demol/）分离：demol 持有共享基建（cache/计划/修正器/双头词表/
icfeat 特征），本包只放 GotenNet 侧的轨道实现。上游 fork 的 GotenNet
本体在 vendor/gotennet/（MIT）。

入口：``goten.track``（GotenTrack / GotenTrackConfig / build_goten_track）。
"""

from .track import (  # noqa: F401
    GotenTrack,
    GotenTrackConfig,
    build_goten_track,
    vendor_importable,
)

__all__ = [
    "GotenTrack",
    "GotenTrackConfig",
    "build_goten_track",
    "vendor_importable",
]
