"""Visual proof of the real 6-DoF pose numbers (median 112.7 deg rotation error): overlay the ICP-fitted
pose (green) against the actual ground-truth pose (cyan) on real frames, so the error is visible, not just
a number. Small frame sample -- kept light since eval_verified.py is running concurrently."""
import sys, json, time
import numpy as np, cv2, open3d as o3d
sys.path.insert(0, "/home/zeux/parts_detector")
from partsid.core import Gallery
from partsid.pipeline import build_detector
from partsid.pose import FlatRestPoseEstimator, ICPPoseEstimator
from tless_io import load, frames, best_match, OBJ_IDS, NAMES, TEST_SCENES

GALLERY = "/home/zeux/parts_detector/tless_gallery.npz"
MESH_DIR = "/home/zeux/parts_detector/bop_tless/models_cad"

meshes = {NAMES[i]: o3d.io.read_triangle_mesh(f"{MESH_DIR}/obj_{OBJ_IDS[i]:06d}.ply") for i in range(len(OBJ_IDS))}
mesh_pts = {n: np.asarray(m.sample_points_uniformly(250).points) for n, m in meshes.items()}   # sparse for drawing
det = build_detector(GALLERY)
flat = FlatRestPoseEstimator()
det.pose_estimator = ICPPoseEstimator(meshes, initializer=flat)

def project(pts_mm, R, t, K):
    cam = (pts_mm @ R.T) + t
    cam = cam[cam[:, 2] > 50]   # drop points behind/too close to the camera
    if len(cam) == 0: return np.empty((0, 2))
    u = cam[:, 0] * K.fx / cam[:, 2] + K.cx
    v = cam[:, 1] * K.fy / cam[:, 2] + K.cy
    return np.stack([u, v], 1)

vw = None
n_shown = 0
for sc in TEST_SCENES:
    gt = json.load(open(f"bop_tless/test_primesense/{sc}/scene_gt.json"))
    for fr in frames(sc)[::10][:3]:   # a few spread-out frames per scene
        rgb, depth, K, masks = load(sc, fr)
        regions = det.process(rgb, depth, K)
        gt_fr = gt[str(int(fr))]
        vis = rgb.copy()
        any_pose = False
        for r in regions:
            if not r.accepted: continue
            x, y, w, h = r.bbox
            col = (60, 200, 60) if r.pose is not None else (0, 150, 255)
            cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 2)
            cv2.putText(vis, r.class_name, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            if r.pose is None or r.pose.method != "icp_mesh": continue
            best_iou, best_g = 0, None
            for g, m in zip(gt_fr, masks):
                if m["obj_id"] != OBJ_IDS[NAMES.index(r.class_name)]: continue
                iou = (r.mask & m["mask"]).sum() / max(1, (r.mask | m["mask"]).sum())
                if iou > best_iou: best_iou, best_g = iou, g
            pts = mesh_pts[r.class_name]
            fit_px = project(pts, r.pose.R, r.pose.t_mm, K)
            for u, v in fit_px.astype(int):
                if 0 <= u < K.width and 0 <= v < K.height: cv2.circle(vis, (u, v), 1, (60, 230, 60), -1)   # ICP pose: green
            if best_iou >= 0.5 and best_g is not None:
                R_gt = np.array(best_g["cam_R_m2c"]).reshape(3, 3); t_gt = np.array(best_g["cam_t_m2c"])
                gt_px = project(pts, R_gt, t_gt, K)
                for u, v in gt_px.astype(int):
                    if 0 <= u < K.width and 0 <= v < K.height: cv2.circle(vis, (u, v), 1, (255, 220, 0), -1)   # ground truth: cyan
                ang = np.rad2deg(np.arccos(np.clip((np.trace(r.pose.R @ R_gt.T) - 1) / 2, -1, 1)))
                cv2.putText(vis, f"rot err {ang:.0f} deg", (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
                any_pose = True
        cv2.rectangle(vis, (0, 0), (K.width, 20), (0, 0, 0), -1)
        cv2.putText(vis, f"scene {sc} frame {fr}   green dots = ICP-fitted pose, cyan dots = ground truth", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if vw is None: vw = cv2.VideoWriter("/home/zeux/parts_detector/pose_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1, (K.width, K.height))
        vw.write(vis); n_shown += 1
        if any_pose and n_shown <= 8: cv2.imwrite(f"/home/zeux/parts_detector/pose_frame_{n_shown:02d}.png", vis)
if vw is not None: vw.release()
print(f"frames written: {n_shown}  -> /home/zeux/parts_detector/pose_video.mp4")
