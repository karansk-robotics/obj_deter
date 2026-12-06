"""Why are accepted detections wrong? Breaks down the held-out real test by sub-score and confusion pairs."""
import sys, numpy as np, collections
sys.path.insert(0, "/home/zeux/parts_detector")
from partsid import Detector
from partsid.core import Gallery
from tless_io import load, frames, best_match, OBJ_IDS, NAMES, TEST_SCENES

det = Detector("/home/zeux/parts_detector/tless_gallery.npz")
T, M = det.cfg.T, det.cfg.M
rows = []
for sc in TEST_SCENES:
    for fr in frames(sc):
        rgb, depth, K, masks = load(sc, fr)
        for o in det.describe(rgb, depth, K):
            s, app, size, best_any = det.gallery.scores(o["emb"], o["geo"])
            b, score, margin, reasons, _ = det.verdict(o)      # the REAL decision path, not a hand-rolled copy of it
            if reasons: continue
            iou, oid = best_match(o["mask"], masks)
            is_part = iou >= 0.5 and oid is not None
            right = is_part and NAMES[OBJ_IDS.index(oid)] == det.gallery.names[b]
            rows.append(dict(right=right, is_part=is_part, pred=det.gallery.names[b], true=NAMES[OBJ_IDS.index(oid)] if is_part else "none/clutter",
                              app=float(app[b]), size=float(size[b]), score=float(score), margin=margin, iou=float(iou), valid=float(o["valid_frac"]), best_any=best_any))

n = len(rows); right = [r for r in rows if r["right"]]; wrong = [r for r in rows if not r["right"]]
print(f"accepted: {n}  correct: {len(right)} ({len(right)/n:.1%})  wrong: {len(wrong)}")
print(f"  of the wrong ones: {sum(1 for r in wrong if not r['is_part'])} matched NO real part at all (clutter/background/junk fragment)")
print(f"                     {sum(1 for r in wrong if r['is_part'])} matched a real part but with the WRONG identity")
print()
for k in ("app", "size", "score", "margin", "iou", "valid"):
    print(f"  {k:8s}  correct mean {np.mean([r[k] for r in right]):.3f}  wrong mean {np.mean([r[k] for r in wrong]):.3f}")
print()
pairs = collections.Counter((r["true"], r["pred"]) for r in wrong if r["is_part"])
print("top confusions (true -> predicted):")
for (t, p), c in pairs.most_common(10): print(f"  {t:16s} -> {p:16s}  x{c}")
print()
print("wrong-but-no-real-part (fragment/clutter) iou distribution:", np.round(np.percentile([r['iou'] for r in wrong if not r['is_part']], [25,50,75]), 2) if any(not r['is_part'] for r in wrong) else "n/a")
