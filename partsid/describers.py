"""Describer implementations. Single responsibility: region -> feature vector (embedding + geometry).
Knows nothing about galleries, thresholds or identity."""
from __future__ import annotations
import numpy as np
from .interfaces import Describer, Region
from .core import Detector as _LegacyDetector, Config


class DinoV2Describer(Describer):
    """DINOv2 appearance embedding + depth-derived size/position/yaw. Wraps core.Detector's embed()/geometry()
    (same reasoning as DepthPlaneFinder: one tested implementation, reused through composition)."""

    def __init__(self, cfg: Config | None = None, device: str | None = None):
        self.cfg = cfg or Config()
        self._impl = _LegacyDetector(cfg=self.cfg, device=device)   # this one DOES need __init__: loads DINOv2
        self.device = self._impl.dev

    def describe(self, rgb: np.ndarray, regions: list[Region]) -> list[Region]:
        if not regions: return regions
        masks = [r.mask for r in regions]
        E = self._impl.embed(rgb, masks)
        for r, e in zip(regions, E):
            r.embedding = e
            o = dict(mask=r.mask, K=r.K, depth=r.depth, hm=r.hm)
            r.geometry, r.xyz_mm, r.yaw_deg, r.valid_frac = self._impl.geometry(o)
            ys, xs = np.nonzero(r.mask); H, W = r.K.height, r.K.width
            r.border = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2
        return regions
