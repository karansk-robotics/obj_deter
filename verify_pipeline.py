"""Regression check: does the new SOLID PartsDetector agree with the already-tested core.Detector on real
frames? Then: real 6-DoF pose error (ICP) against T-LESS's actual ground-truth poses -- measured, not claimed.
"""
import sys, numpy as np
sys.path.insert(0, "/home/zeux/parts_detector")
from partsid import Detector
from partsid.pipeline import build_detector
from tless_io import load, frames, TEST_SCENES

GALLERY = "/home/zeux/parts_detector/tless_gallery.npz"
MESH_DIR = "/home/zeux/parts_detector/bop_tless/models_cad"

# ---- 1. equivalence check against the legacy, already-measured Detector ----
legacy = Detector(GALLERY)
new = build_detector(GALLERY)   # no mesh_dir yet: should behave identically to legacy on accept/reject + identity

mismatches = checked = 0
sc = TEST_SCENES[0]
for fr in frames(sc)[:10]:
    rgb, depth, K, _ = load(sc, fr)
    old_objs = legacy.describe(rgb, depth, K)
    old_results = [legacy.verdict(o) for o in old_objs]
    new_regions = new.process(rgb, depth, K)
    checked += 1
    if len(old_objs) != len(new_regions):
        mismatches += 1; print(f"  frame {fr}: region COUNT differs: legacy {len(old_objs)} vs new {len(new_regions)}"); continue
    for (b, s, m, reasons, ru), r in zip(old_results, new_regions):
        same = (legacy.gallery.names[b] == r.class_name and abs(s - r.score) < 1e-6
                and abs(m - r.margin) < 1e-6 and set(reasons) == set(r.reasons))
        if not same:
            mismatches += 1
            print(f"  frame {fr}: MISMATCH legacy=({legacy.gallery.names[b]},{s:.3f},{reasons}) new=({r.class_name},{r.score:.3f},{r.reasons})")
print(f"\nequivalence check: {checked} frames, {mismatches} mismatching regions/frames (0 expected)")

# ---- 2. real 6-DoF pose error against T-LESS ground truth ----
import json
from tless_io import OBJ_IDS, NAMES
# T-LESS CAD files are BOP-style "obj_000001.ply"; partsid's generic build_detector() matches a mesh file's
# STEM to the gallery's class name (a sensible default for a real deployment where you name your own mesh
# files to match), which does not hold for this dataset's naming -- so the mapping is built explicitly here,
# in the test script, rather than teaching partsid about one dataset's filename convention.
import open3d as o3d
from partsid.pose import FlatRestPoseEstimator, ICPPoseEstimator
meshes = {NAMES[i]: o3d.io.read_triangle_mesh(f"{MESH_DIR}/obj_{OBJ_IDS[i]:06d}.ply") for i in range(len(OBJ_IDS))}
det = build_detector(GALLERY)
flat = FlatRestPoseEstimator()
det.pose_estimator = ICPPoseEstimator(meshes, initializer=flat)   # Liskov: PartsDetector only ever sees the interface
print(f"\npose estimator supports (has a mesh for): {[n for n in det.class_names if det.pose_estimator.supports(n)]}")
errs = []
for sc in TEST_SCENES:
    gt = json.load(open(f"bop_tless/test_primesense/{sc}/scene_gt.json"))
    for fr in frames(sc):
        rgb, depth, K, masks = load(sc, fr)
        regions = det.process(rgb, depth, K)
        gt_fr = gt[str(int(fr))]
        for r in regions:
            if not r.accepted or r.pose is None or r.pose.method != "icp_mesh": continue
            best_iou, best_g = 0, None
            for g, m in zip(gt_fr, masks):
                if m["obj_id"] != OBJ_IDS[NAMES.index(r.class_name)]: continue
                inter = (r.mask & m["mask"]).sum(); union = (r.mask | m["mask"]).sum()
                iou = inter / union if union else 0
                if iou > best_iou: best_iou, best_g = iou, g
            if best_iou < 0.5 or best_g is None: continue
            R_gt = np.array(best_g["cam_R_m2c"]).reshape(3, 3); t_gt = np.array(best_g["cam_t_m2c"])
            ang = np.rad2deg(np.arccos(np.clip((np.trace(r.pose.R @ R_gt.T) - 1) / 2, -1, 1)))
            t_err = float(np.linalg.norm(r.pose.t_mm - t_gt))
            obj_id = OBJ_IDS[NAMES.index(r.class_name)]
            errs.append((r.class_name, ang, t_err, r.pose.fit_error_mm, best_iou, r.pose.R.copy(), R_gt, obj_id))
            if len(errs) <= 15: print(f"  {r.class_name:8s} iou {best_iou:.2f}  rot_err {ang:6.1f} deg  trans_err {t_err:7.1f} mm  icp_fit {r.pose.fit_error_mm:.2f} mm")

if errs:
    ang = np.array([e[1] for e in errs]); t = np.array([e[2] for e in errs])
    print(f"\n{len(errs)} accepted detections with ICP pose vs ground truth:")
    print(f"  rotation error (RAW, symmetry-naive)       median {np.median(ang):.1f} deg")
    print(f"  translation error                          median {np.median(t):.1f} mm")

    # Symmetry-aware rotation error: 5 of these 9 parts (obj01/02/03/04/24) have CONTINUOUS rotational
    # symmetry about their own axis per bop_tless/models_cad/models_info.json -- any yaw is visually
    # identical, so the raw metric above penalizes a correct pose purely for "wrong yaw" on over half the
    # test set. This is the standard BOP way to measure it: for a continuous-symmetry axis, compare only
    # the axis direction; for discrete symmetry, take the minimum error over the listed equivalent
    # rotations (including no transform).
    sym_info = json.load(open(f"{MESH_DIR}/models_info.json"))

    def sym_angle(R_pred, R_gt, obj_id):
        info = sym_info[str(obj_id)]
        cont = info.get("symmetries_continuous")
        if cont:
            axis = np.array(cont[0]["axis"], float)
            a, b = R_pred @ axis, R_gt @ axis
            return float(np.rad2deg(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        best = float(np.rad2deg(np.arccos(np.clip((np.trace(R_pred @ R_gt.T) - 1) / 2, -1, 1))))
        for s in info.get("symmetries_discrete", []):
            Rs = np.array(s).reshape(4, 4)[:3, :3]
            a = float(np.rad2deg(np.arccos(np.clip((np.trace(R_pred @ (R_gt @ Rs).T) - 1) / 2, -1, 1))))
            best = min(best, a)
        return best

    sym_ang = np.array([sym_angle(e[5], e[6], e[7]) for e in errs])
    print(f"  rotation error (SYMMETRY-AWARE)            median {np.median(sym_ang):.1f} deg  <- the honest number")
    by_class = {}
    for e, a in zip(errs, sym_ang): by_class.setdefault(e[0], []).append(a)
    for cls, vals in sorted(by_class.items()):
        print(f"    {cls:8s} n={len(vals):3d}  symmetry-aware median {np.median(vals):6.1f} deg  (raw median {np.median([e[1] for e in errs if e[0]==cls]):6.1f} deg)")
else:
    print("\nno accepted detections with ICP pose matched to ground truth in this sample -- coverage is still ~1.5% (see eval_tless.py), so a small sample often finds none")
