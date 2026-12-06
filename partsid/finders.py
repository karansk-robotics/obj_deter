"""ObjectFinder implementations. Single responsibility: depth -> candidate regions. Knows nothing about
appearance, identity or acceptance -- that separation is what lets `fix the touching-parts problem` (done
once, in DepthPlaneFinder) never touch identification code, and lets a future finder (e.g. one seeded from
an RGB segmenter instead of depth) be swapped in without changing Describer/Identifier/Decider at all."""
from __future__ import annotations
import numpy as np
from .interfaces import ObjectFinder, Region
from .core import Detector as _LegacyDetector, Config, Intrinsics


class DepthPlaneFinder(ObjectFinder):
    """RANSAC table-plane removal + watershed split of touching parts. Wraps the exact, already-tested
    find()/_split()/height_map() logic in core.Detector (composition, not copy-paste -- one implementation,
    no risk of the SOLID refactor silently behaving differently from what was measured on real data)."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self._impl = _LegacyDetector.__new__(_LegacyDetector)   # borrow the method bodies without its torch model
        self._impl.cfg = self.cfg
        self.last_plane_normal: np.ndarray | None = None        # set by the most recent find(): unit vector,
        self.last_plane_d: float | None = None                  # camera frame -- a PoseEstimator reads these

    def find(self, depth: np.ndarray, K: Intrinsics) -> list[Region]:
        raw = self._impl.find(depth, K)      # list[dict] as before: mask, hm, depth, K, plane_frac, bbox
        self.last_plane_normal, self.last_plane_d = self._impl._last_plane
        return [Region(mask=o["mask"], depth=o["depth"], K=o["K"], bbox=o["bbox"], hm=o["hm"]) for o in raw]
