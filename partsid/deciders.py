"""Decider implementations. Single responsibility: turn a score + region quality into accept/reject + reasons.
Knows nothing about how the score was computed -- swap Identifier (e.g. a future learned classifier) and
ThresholdDecider keeps working unchanged (Open/Closed)."""
from __future__ import annotations
from .interfaces import Decider, Region
from .core import Config


class ThresholdDecider(Decider):
    """Accept iff score >= T, margin >= M, the region has enough real depth, and it doesn't touch the frame
    border (a part cut off at the edge can't be measured reliably). T and M are set by calibrate() against
    a held-out calibration set -- never hand-picked (see core.calibrate)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def decide(self, score: float, margin: float, region: Region, extra_reasons: list[str]) -> tuple[bool, list[str]]:
        c = self.cfg
        reasons = list(extra_reasons)
        if score < c.T: reasons.append("low_score")
        if margin < c.M: reasons.append("ambiguous")
        if region.valid_frac < c.min_valid_frac: reasons.append("sparse_depth")
        if region.border: reasons.append("touches_image_border")
        return not reasons, reasons
