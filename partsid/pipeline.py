"""PartsDetector: the public, portable entry point. Depends only on the interfaces (Dependency Inversion) --
it never imports finders/describers/identifiers/deciders/pose directly, so it works unchanged with any future
implementation of any stage. `process()` is a Template Method: the five-step order (find -> describe ->
identify -> decide -> pose) is fixed here, once; each STEP's behavior is delegated to whichever component
was injected. This is the one class an application integrates against; everything else is a swappable part.
"""
from __future__ import annotations
import numpy as np
from .interfaces import ObjectFinder, Describer, Identifier, Decider, PoseEstimator, Region


class PartsDetector:
    def __init__(self, finder: ObjectFinder, describer: Describer, identifier: Identifier,
                 decider: Decider, pose_estimator: PoseEstimator | None = None):
        self.finder, self.describer, self.identifier, self.decider, self.pose_estimator = \
            finder, describer, identifier, decider, pose_estimator

    def process(self, rgb: np.ndarray, depth: np.ndarray, K) -> list[Region]:
        regions = self.finder.find(depth, K)
        if not regions:
            return []
        plane_normal = getattr(self.finder, "last_plane_normal", None)
        for r in regions: r.plane_normal = plane_normal
        regions = self.describer.describe(rgb, regions)
        for r in regions:
            b, score, margin, extra_reasons, runner_up = self.identifier.identify(r)
            r.score, r.margin, r.runner_up = score, margin, runner_up
            r.accepted, r.reasons = self.decider.decide(score, margin, r, extra_reasons)
            if r.accepted and self.pose_estimator is not None and self.pose_estimator.supports(r.class_name):
                r.pose = self.pose_estimator.estimate(r)
        return regions

    @property
    def class_names(self) -> list[str]:
        return self.identifier.class_names


def build_detector(gallery_path: str, mesh_dir: str | None = None, device: str | None = None) -> PartsDetector:
    """Factory (Builder pattern): the one call an application needs. Wires the default, tested components
    together from a saved gallery; pass mesh_dir (a folder of <class_name>.ply files, millimetres) to get
    mesh-refined 6-DoF pose in addition to detection -- omit it and detection still works, just without pose."""
    from .core import Gallery
    from .finders import DepthPlaneFinder
    from .describers import DinoV2Describer
    from .identifiers import GalleryIdentifier
    from .deciders import ThresholdDecider
    from .pose import FlatRestPoseEstimator, ICPPoseEstimator

    gallery = Gallery.load(gallery_path)
    cfg = gallery.cfg
    finder = DepthPlaneFinder(cfg)
    describer = DinoV2Describer(cfg, device=device)
    identifier = GalleryIdentifier(gallery)
    decider = ThresholdDecider(cfg)
    flat = FlatRestPoseEstimator()
    pose_estimator = flat
    if mesh_dir is not None:
        import open3d as o3d
        from pathlib import Path
        meshes = {}
        for p in Path(mesh_dir).glob("*.ply"):
            if p.stem in identifier.class_names:
                meshes[p.stem] = o3d.io.read_triangle_mesh(str(p))
        if meshes:
            pose_estimator = ICPPoseEstimator(meshes, initializer=flat)
    return PartsDetector(finder, describer, identifier, decider, pose_estimator)
