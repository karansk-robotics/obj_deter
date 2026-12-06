"""Fix #1 test: does mesh-shape verification (ICP tie-break on ambiguous candidates) beat the plain
GalleryIdentifier baseline (68.2% precision, tless_run5.log)? Same gallery, same thresholds, same held-out
scenes -- only the Identifier changes, so this is a direct, fair comparison."""
import sys, time, json
import numpy as np, open3d as o3d
sys.path.insert(0, "/home/zeux/parts_detector")
from partsid.core import Gallery, wilson
from partsid.finders import DepthPlaneFinder
from partsid.describers import DinoV2Describer
from partsid.identifiers import GalleryIdentifier, MeshVerifiedIdentifier
from partsid.deciders import ThresholdDecider
from partsid.pose import FlatRestPoseEstimator
from partsid.pipeline import PartsDetector
from tless_io import load, frames, best_match, OBJ_IDS, NAMES, TEST_SCENES

GALLERY = "/home/zeux/parts_detector/tless_gallery.npz"
MESH_DIR = "/home/zeux/parts_detector/bop_tless/models_cad"

gallery = Gallery.load(GALLERY)
cfg = gallery.cfg
meshes = {NAMES[i]: o3d.io.read_triangle_mesh(f"{MESH_DIR}/obj_{OBJ_IDS[i]:06d}.ply") for i in range(len(OBJ_IDS))}
flat = FlatRestPoseEstimator()

def make_detector(use_verification):
    base = GalleryIdentifier(gallery)
    ident = MeshVerifiedIdentifier(base, meshes, flat) if use_verification else base
    return PartsDetector(DepthPlaneFinder(cfg), DinoV2Describer(cfg), ident, ThresholdDecider(cfg)), ident

for label, use_v in (("BASELINE (appearance+size only)", False), ("FIX #1 (mesh-shape verified)", True)):
    det, ident = make_detector(use_v)
    n_gt = n_regions = n_acc = n_acc_right = 0
    lat = []
    for sc in TEST_SCENES:
        for fr in frames(sc):
            rgb, depth, K, masks = load(sc, fr)
            n_gt += len(masks)
            t0 = time.perf_counter()
            regions = det.process(rgb, depth, K)
            lat.append((time.perf_counter() - t0) * 1e3)
            n_regions += len(regions)
            for r in regions:
                if not r.accepted: continue
                n_acc += 1
                iou, oid = best_match(r.mask, masks)
                is_part = iou >= 0.5 and oid is not None
                n_acc_right += is_part and NAMES[OBJ_IDS.index(oid)] == r.class_name
    prec = n_acc_right / max(1, n_acc)
    lo, hi = wilson(n_acc_right, n_acc)
    lat = np.array(lat)
    print(f"\n=== {label} ===")
    print(f"  real part instances: {n_gt}   accepted: {n_acc}   correct: {n_acc_right}")
    print(f"  PRECISION: {prec:.1%}  (95% CI {lo:.1%}-{hi:.1%})   coverage: {n_acc/max(1,n_regions):.1%}")
    print(f"  latency per frame: median {np.median(lat):.0f} ms  p95 {np.percentile(lat,95):.0f} ms  max {lat.max():.0f} ms")
    if use_v:
        print(f"  shape (ICP) verification actually ran on: {ident.shape_checks_run} of {n_regions} total candidate regions ({ident.shape_checks_run/max(1,n_regions):.2%})")
