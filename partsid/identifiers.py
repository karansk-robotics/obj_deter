"""Identifier implementations. Single responsibility: feature vector -> (class, score, margin) against a
reference gallery. Knows nothing about accept/reject thresholds -- that's a Decider's job."""
from __future__ import annotations
import numpy as np
from .interfaces import Identifier, Region
from .core import Gallery, Config


class GalleryIdentifier(Identifier):
    """Matches a region's embedding + geometry against a Gallery of reference photos per part. The scoring
    itself (appearance x size blend + an absolute 'is this even a known part' floor) lives in Gallery.scores
    (core.py) so eval_tless.py's calibrate() keeps exercising the exact same code this uses."""

    def __init__(self, gallery: Gallery):
        self.gallery = gallery

    @property
    def class_names(self) -> list[str]:
        return self.gallery.names

    def identify(self, region: Region) -> tuple[int, float, float, list[str], str]:
        s, app, size, best_any = self.gallery.scores(region.embedding, region.geometry)
        order = np.argsort(s)[::-1]; b, r = int(order[0]), int(order[1])
        margin = float(s[b] - s[r])
        reasons = []
        c = self.gallery.cfg
        if size[b] < c.min_size_score: reasons.append("size_mismatch")
        if best_any < c.min_app_floor: reasons.append("not_a_known_part")
        region.class_id, region.class_name = b, self.gallery.names[b]
        return b, float(s[b]), margin, reasons, self.gallery.names[r]


class MeshVerifiedIdentifier(Identifier):
    """Decorator (wraps a GalleryIdentifier, same Identifier interface, so PartsDetector/ThresholdDecider
    need no changes -- Open/Closed, Liskov substitutable with the base it wraps).

    Fix for a real, measured failure mode: DINOv2 appearance confuses visually-similar parts that are
    geometrically distinct (seen on real data: obj03<->obj04 x12, obj01<->obj02 x7 -- see AGENT.md). The fix
    is to re-rank the top few candidates by how well their ACTUAL CAD SHAPE fits the region's own depth
    points (a quick ICP), not just 2-D appearance. Two look-alike parts usually still differ enough in
    real 3-D shape for this to separate them.

    This is NOT run on every region -- only when the base identifier is already ambiguous (margin below
    `ambiguous_margin` but still plausibly a known part). Most of the ~9000 candidate regions in a real
    scene are junk/background that the base identifier already rejects outright; running ICP on all of
    them would be far too slow. Shape verification is the EXPENSIVE tie-breaker, kept rare by design.
    """

    def __init__(self, base: GalleryIdentifier, meshes: dict, pose_initializer, top_k: int = 3,
                 n_points: int = 500, yaw_restarts=(0, 60, 120, 180, 240, 300), ambiguous_margin: float = 0.15,
                 w_shape: float = 0.5):
        self.base, self.meshes, self.init = base, meshes, pose_initializer
        self.top_k, self.n_points, self.yaw_restarts = top_k, n_points, yaw_restarts
        self.ambiguous_margin, self.w_shape = ambiguous_margin, w_shape
        self._mesh_pts = {}
        self.shape_checks_run = 0   # exposed so a caller can confirm the "rare" claim on their own data

    @property
    def class_names(self) -> list[str]:
        return self.base.class_names

    def _mesh_points(self, name: str) -> np.ndarray:
        if name not in self._mesh_pts:
            pcd = self.meshes[name].sample_points_uniformly(self.n_points)
            self._mesh_pts[name] = np.asarray(pcd.points)
        return self._mesh_pts[name]

    def _shape_fit_score(self, region: Region, class_name: str, init_pose) -> float:
        """exp(-rmse / scale): 1.0 for a near-perfect fit, falling off smoothly; scale is a few mm, matched
        to the depth noise levels measured on real data (see AGENT.md)."""
        import open3d as o3d
        from .pose import _points_from_region
        scene_pts = _points_from_region(region)
        if len(scene_pts) < 20: return 0.0
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self._mesh_points(class_name)))
        src.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5.0, max_nn=30))
        tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene_pts))
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5.0, max_nn=30))
        best_rmse = float("inf")
        for deg in self.yaw_restarts:
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            T0 = np.eye(4); T0[:3, :3] = init_pose.R @ Rz; T0[:3, 3] = init_pose.t_mm
            r = o3d.pipelines.registration.registration_icp(
                src, tgt, max_correspondence_distance=15.0, init=T0,
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25))
            if r.fitness > 0: best_rmse = min(best_rmse, r.inlier_rmse)
        return float(np.exp(-best_rmse / 3.0)) if best_rmse < float("inf") else 0.0

    def identify(self, region: Region) -> tuple[int, float, float, list[str], str]:
        G = self.base.gallery
        s, app, size, best_any = G.scores(region.embedding, region.geometry)
        order = np.argsort(s)[::-1]; b, r = int(order[0]), int(order[1])
        margin = float(s[b] - s[r])
        reasons = []
        c = G.cfg
        if size[b] < c.min_size_score: reasons.append("size_mismatch")
        if best_any < c.min_app_floor: reasons.append("not_a_known_part")

        candidates = [int(i) for i in order[: self.top_k] if G.names[i] in self.meshes]
        if reasons or margin >= self.ambiguous_margin or len(candidates) < 2:
            region.class_id, region.class_name = b, G.names[b]
            return b, float(s[b]), margin, reasons, G.names[r]   # confident, or no mesh backup -> skip ICP

        init_pose = self.init.estimate(region)
        if init_pose is None:
            region.class_id, region.class_name = b, G.names[b]
            return b, float(s[b]), margin, reasons, G.names[r]

        self.shape_checks_run += 1
        shape = {i: self._shape_fit_score(region, G.names[i], init_pose) for i in candidates}
        blended = {i: (1 - self.w_shape) * float(s[i]) + self.w_shape * shape[i] for i in candidates}
        ranked = sorted(candidates, key=lambda i: -blended[i])
        b2 = ranked[0]
        r2_score = blended[ranked[1]] if len(ranked) > 1 else float(s[r])
        new_margin = blended[b2] - r2_score
        region.class_id, region.class_name = b2, G.names[b2]
        return b2, float(blended[b2]), float(new_margin), reasons, G.names[ranked[1] if len(ranked) > 1 else r]
