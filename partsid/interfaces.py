"""Interfaces (Dependency Inversion): every stage is defined by an abstract contract, not a concrete class.
PartsDetector (pipeline.py) depends only on these; swap any implementation without touching it or the others
(Open/Closed). Each class below has exactly one reason to change (Single Responsibility):
  ObjectFinder   -- turns a depth map into candidate object regions. Nothing about appearance or identity.
  Describer      -- turns one region into a feature vector (embedding + geometry). Nothing about matching.
  Identifier     -- turns a feature vector into (class, score, margin) against a gallery. Nothing about accept/reject.
  Decider        -- turns a score into accept/reject + reasons. Nothing about where the score came from.
  PoseEstimator  -- turns a region + identity into a 6-DoF pose. Nothing about detection.
Each is substitutable for another implementing the same interface (Liskov): PartsDetector never inspects
which concrete class it was given, only calls the interface methods.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class Region:
    """One candidate object: everything downstream stages need, nothing they don't (Interface Segregation --
    a Describer only reads mask/depth/K; a PoseEstimator additionally reads identity, set later by Identifier)."""
    mask: np.ndarray
    depth: np.ndarray
    K: "Intrinsics"
    bbox: tuple
    hm: np.ndarray | None = None          # height-above-table map from the Finder; a Describer needs it too
    plane_normal: np.ndarray | None = None  # table normal (camera frame), set by the orchestrator from the
                                             # Finder's last_plane_normal -- a PoseEstimator needs it, scene-wide
    valid_frac: float = 1.0
    border: bool = False
    embedding: np.ndarray | None = None
    geometry: np.ndarray | None = None   # (long_mm, short_mm, height_mm)
    xyz_mm: tuple | None = None
    yaw_deg: float | None = None
    class_id: int | None = None          # filled in by Identifier
    class_name: str | None = None
    runner_up: str | None = None
    score: float | None = None
    margin: float | None = None
    accepted: bool = False               # filled in by Decider
    reasons: list = None                 # why not accepted (empty list if accepted); None until a Decider runs
    pose: "Pose6D | None" = None         # filled in by PoseEstimator, only for accepted regions whose class it supports


@dataclass
class Pose6D:
    """A 6-DoF pose: 3x3 rotation + mm translation, in the CAMERA frame, plus how well it fits (for a Decider
    or a caller to threshold on) and which method produced it (so a caller can tell a coarse estimate from a
    mesh-refined one without inspecting types -- Liskov substitutability)."""
    R: np.ndarray            # 3x3, camera frame
    t_mm: np.ndarray         # (3,), camera frame, millimetres
    fit_error_mm: float      # mean point-to-point residual after fitting (lower is better); nan if not computed
    method: str


class ObjectFinder(ABC):
    @abstractmethod
    def find(self, depth: np.ndarray, K: "Intrinsics") -> list[Region]: ...


class Describer(ABC):
    @abstractmethod
    def describe(self, rgb: np.ndarray, regions: list[Region]) -> list[Region]:
        """Fills embedding/geometry/xyz_mm/yaw_deg on each region (and returns the same list) -- mutate-and-return
        keeps this a single pass over the batch, which matters for the DINOv2 embedder (one batched GPU call)."""


class Identifier(ABC):
    @abstractmethod
    def identify(self, region: Region) -> tuple[int, float, float, list[str], str]:
        """-> (best_class_id, best_score, margin_over_runner_up, reasons_this_identity_is_untrustworthy, runner_up_name)"""

    @property
    @abstractmethod
    def class_names(self) -> list[str]: ...


class Decider(ABC):
    @abstractmethod
    def decide(self, score: float, margin: float, region: Region, extra_reasons: list[str]) -> tuple[bool, list[str]]:
        """-> (accept, all_reasons). A Decider may ALSO reject on region quality (valid_frac, border), which is
        why region is passed in, not just the identifier's score."""


class PoseEstimator(ABC):
    @abstractmethod
    def estimate(self, region: Region) -> Pose6D | None:
        """None if this region's identity has no pose model available (e.g. no CAD mesh for that class) --
        callers must handle that, never assume every accepted detection yields a pose."""

    @abstractmethod
    def supports(self, class_name: str) -> bool: ...
