"""Test the SAME partsid pipeline (unmodified) on REAL RGB-D photos: BOP T-LESS, real industrial parts,
shot with a real PrimeSense RGB-D sensor (same sensor family/class as RealSense: structured-light RGB-D,
mm-scale depth, similar noise character). No synthetic data below this line.
Protocol matches the simulated self-test: gallery scenes -> calibrate scenes -> held-out test scenes, never overlapping.
"""
import json, glob, time, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
import sys
sys.path.insert(0, "/home/zeux/parts_detector")
from partsid import Intrinsics

ROOT = Path("/home/zeux/parts_detector/bop_tless/test_primesense")
OBJ_IDS = [1, 4, 3, 2, 9, 23, 7, 24, 20]          # the 9 best-represented real parts
NAMES = [f"obj{o:02d}" for o in OBJ_IDS]
# Each T-LESS scene is ONE fixed multi-object arrangement filmed from ~50 different angles.
# Which of our 9 classes appear varies scene to scene, so scenes are hand-assigned to cover all 9
# classes in each split, with NO scene id reused across splits (no leakage between gallery/calib/test).
GALLERY_SCENES = [f"{i:06d}" for i in (9, 10, 5, 2)]     # covers classes 1,2,3,4,20,23,24,9,7
CALIB_SCENES = [f"{i:06d}" for i in (20, 8, 11, 6)]      # covers 1,2,3,4,23,24,9,7 (disjoint scenes from gallery)
TEST_SCENES = [f"{i:06d}" for i in (7, 12, 13, 14, 17, 19, 1)]  # held-out scenes, covers all 9, disjoint from above (18 excluded: near-duplicate of 17)


def load(scene, frame):
    d = ROOT / scene
    rgb = np.array(Image.open(d / "rgb" / f"{frame}.png").convert("RGB"))[..., ::-1].copy()  # -> BGR, what our pipeline expects
    depth = np.array(Image.open(d / "depth" / f"{frame}.png")).astype(np.float32)
    cam = json.load(open(d / "scene_camera.json"))[str(int(frame))]
    depth *= cam["depth_scale"]                      # -> millimetres (same units our pipeline uses)
    fx, _, cx, _, fy, cy, *_ = cam["cam_K"]
    K = Intrinsics(fx, fy, cx, cy, rgb.shape[1], rgb.shape[0])
    gt = json.load(open(d / "scene_gt.json"))[str(int(frame))]
    info = json.load(open(d / "scene_gt_info.json"))[str(int(frame))]
    masks = []
    for i, (o, ii) in enumerate(zip(gt, info)):
        if o["obj_id"] not in OBJ_IDS: continue
        m = np.array(Image.open(d / "mask_visib" / f"{frame}_{i:06d}.png")) > 0
        masks.append(dict(obj_id=o["obj_id"], mask=m, visib=ii["visib_fract"], px=ii["px_count_visib"]))
    return rgb, depth, K, masks


def frames(scene):
    return sorted(p.stem for p in (ROOT / scene / "rgb").glob("*.png"))


def best_match(region_mask, masks):
    best, bo = 0.0, None
    for g in masks:
        inter = (region_mask & g["mask"]).sum(); union = (region_mask | g["mask"]).sum()
        iou = inter / union if union else 0
        if iou > best: best, bo = iou, g["obj_id"]
    return best, bo


