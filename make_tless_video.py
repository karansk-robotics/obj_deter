"""Annotated detection video from REAL held-out T-LESS test frames (not synthetic), using the
calibrated detector eval_tless.py just built. Run this AFTER eval_tless.py has finished.
Only ACCEPTED detections are drawn (green=correct, red=wrong) -- rejected/flagged candidate
regions are not shown, so the video reads as "what the system actually detected", not every
candidate blob it looked at and threw away."""
import sys, time; sys.path.insert(0, "/home/zeux/parts_detector")
import numpy as np, cv2
from partsid import Detector, Config
from partsid.core import Gallery
from tless_io import load, frames, best_match, OBJ_IDS, NAMES, TEST_SCENES

det = Detector(cfg=Config())
det.gallery = Gallery.load("/home/zeux/parts_detector/tless_gallery.npz")
W, H = None, None
rows = []
vw = None
for sc in TEST_SCENES:
    fl = frames(sc)[::3][:16]                         # every 3rd frame, up to 16 per scene -> steady walk-through
    for fr in fl:
        rgb, depth, K, masks = load(sc, fr)
        if W is None:
            W, H = K.width, K.height
            vw = cv2.VideoWriter("/home/zeux/parts_detector/tless_detection_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 6, (W, H))
        t0 = time.perf_counter()
        found = det.describe(rgb, depth, K)
        ms = (time.perf_counter() - t0) * 1e3
        vis = rgb.copy(); ok = bad = 0
        for o in found:
            b, scv, mg, reasons, _ = det.verdict(o)
            if reasons: continue                        # not accepted -> not "detected": don't draw it
            iou, oid = best_match(o["mask"], masks)
            is_part = iou >= 0.5 and oid is not None
            right = is_part and NAMES[OBJ_IDS.index(oid)] == det.gallery.names[b]
            x, y, w, h = o["bbox"]
            col = (60, 200, 60) if right else (60, 60, 230); lab = det.gallery.names[b] + ("" if right else "!")
            ok += right; bad += not right
            cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 2)
            (tw, th_), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
            cv2.rectangle(vis, (x - 2, y - th_ - 9), (x - 2 + tw + 4, y - 2), (0, 0, 0), -1)
            cv2.putText(vis, lab, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
        cv2.rectangle(vis, (0, 0), (W, 22), (0, 0, 0), -1)
        cv2.putText(vis, f"scene {sc} frame {fr}   detected: {ok+bad}  (correct {ok}  wrong {bad})", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(vis)
        rows.append((sc, fr, ok, bad, ms))
vw.release()
R = rows
print(f"video frames: {len(R)}  total detected {sum(r[2]+r[3] for r in R)}  (correct {sum(r[2] for r in R)}  wrong {sum(r[3] for r in R)})")
print("saved /home/zeux/parts_detector/tless_detection_video.mp4")
