import sys; sys.path.insert(0, "/home/zeux/parts_detector")
from partsid import Detector, Config, Intrinsics
from partsid.core import wilson, Gallery
from tless_io import *

print(f"T-LESS real-sensor test. Parts: {NAMES}")
print(f"gallery scenes {GALLERY_SCENES}  calib scenes {CALIB_SCENES}  held-out test scenes {TEST_SCENES}")

det = Detector(cfg=Config())

# ---- gallery: clean, well-visible real instances from the FIND stage (not ground-truth masks) ----
E, G, L = [], [], []
per_class = {o: 0 for o in OBJ_IDS}
for sc in GALLERY_SCENES:
    for fr in frames(sc):
        rgb, depth, K, masks = load(sc, fr)
        if not masks: continue
        found = det.describe(rgb, depth, K)
        for o in found:
            iou, oid = best_match(o["mask"], masks)
            if iou < 0.5 or oid is None: continue
            gmask = next(g for g in masks if g["obj_id"] == oid)
            if gmask["visib"] < 0.8 or o["border"] or per_class[oid] >= 20: continue
            E.append(o["emb"]); G.append(o["geo"]); L.append(OBJ_IDS.index(oid)); per_class[oid] += 1
print("gallery crops per part:", {NAMES[i]: per_class[o] for i, o in enumerate(OBJ_IDS)})
from partsid.core import Gallery
gal = Gallery(np.stack(E), np.stack(G), np.array(L), NAMES, det.cfg)
det.gallery = gal

# ---- calibrate thresholds on separate scenes ----
def collect(scenes, with_latency=False):
    rows, lat = [], []
    for sc in scenes:
        for fr in frames(sc):
            rgb, depth, K, masks = load(sc, fr)
            t0 = time.perf_counter()
            found = det.describe(rgb, depth, K)
            if with_latency: lat.append((time.perf_counter() - t0) * 1e3)
            for o in found:
                iou, oid = best_match(o["mask"], masks)
                b, sc_, mg, reasons, _ = det.verdict(o, T=-9, M=-9)
                is_gt_part = iou >= 0.5 and oid is not None
                right = is_gt_part and NAMES[OBJ_IDS.index(oid)] == det.gallery.names[b]
                rows.append(dict(is_part=is_gt_part, right=right, score=sc_, margin=mg, reasons=reasons))
    return rows, lat

calib_rows, _ = collect(CALIB_SCENES)
n = len(calib_rows)
best = None
for T in np.linspace(0.3, 0.95, 27):
    for M in (0.0, 0.02, 0.05, 0.08, 0.12, 0.2):
        acc = [(not r["reasons"] and r["score"] >= T and r["margin"] >= M, r["is_part"] and r["right"]) for r in calib_rows]
        a = sum(x for x, _ in acc); ok = sum(x and y for x, y in acc)
        prec = ok / a if a else 0; lo = wilson(ok, a)[0]
        cand = (lo >= 0.98, a / n, prec, T, M, lo)
        if cand[0] and (best is None or cand[1] > best[1]): best = cand
if best is None:
    # fall back to best achievable precision if 99% isn't reachable on this real, harder dataset
    scored = []
    for T in np.linspace(0.3, 0.95, 27):
        for M in (0.0, 0.05, 0.1, 0.2):
            acc = [(not r["reasons"] and r["score"] >= T and r["margin"] >= M, r["is_part"] and r["right"]) for r in calib_rows]
            a = sum(x for x, _ in acc); ok = sum(x and y for x, y in acc)
            if a >= 20: scored.append((ok / a, a / n, T, M))
    prec, cov, T, M = max(scored)
    print(f"  WARNING: 99% precision not reachable on this calibration set; best achievable {prec:.1%} at T={T:.2f} M={M:.2f} (coverage {cov:.1%})")
else:
    _, cov, prec, T, M, lo = best
    print(f"  T={T:.2f} M={M:.2f}: acts on {cov:.1%}, precision {prec:.1%} (95% CI lower {lo:.1%}), n={n}")
det.gallery.cfg.T, det.gallery.cfg.M = float(T), float(M)
det.gallery.save("/home/zeux/parts_detector/tless_gallery.npz")

# ---- held-out test ----
test_rows, lat = collect(TEST_SCENES, with_latency=True)
parts_total = sum(r["is_part"] for r in test_rows)
accepted = [r for r in test_rows if not r["reasons"] and r["score"] >= T and r["margin"] >= M]
acc_right = sum(r["is_part"] and r["right"] for r in accepted)
prec = acc_right / max(1, len(accepted))
lo, hi = wilson(acc_right, len(accepted))
found_real = sum(r["is_part"] for r in test_rows)
print(f"\nHELD-OUT real test (scenes {TEST_SCENES[0]}-{TEST_SCENES[-1]}, never used for gallery/thresholds):")
print(f"  real part instances seen by camera : {parts_total}")
print(f"  regions found by the pipeline (total, incl. non-target objects/background) : {len(test_rows)}")
print(f"  accepted (passed the gate)          : {len(accepted)}")
print(f"  accepted AND correct identity        : {acc_right}")
print(f"  PRECISION on accepted detections     : {prec:.1%}  (95% CI {lo:.1%}-{hi:.1%})")
print(f"  coverage (share of regions accepted) : {len(accepted)/max(1,len(test_rows)):.1%}")
lat = np.array(lat)
print(f"  latency (describe, per FRAME not per object): median {np.median(lat):.0f} ms  p95 {np.percentile(lat,95):.0f} ms  p99 {np.percentile(lat,99):.0f} ms  max {lat.max():.0f} ms")

def _n(x): return int(x) if hasattr(x, 'item') and 'int' in str(type(x)) else (float(x) if hasattr(x, 'item') else x)
json.dump(dict(gallery={k: _n(v) for k, v in per_class.items()}, calib=dict(T=_n(T), M=_n(M), n=_n(n)),
          test=dict(parts=_n(parts_total), regions=_n(len(test_rows)), accepted=_n(len(accepted)), correct=_n(acc_right),
          precision=_n(prec), ci=[_n(lo), _n(hi)],
          latency_ms=dict(median=float(np.median(lat)), p95=float(np.percentile(lat, 95)), p99=float(np.percentile(lat, 99)), max=float(lat.max())))),
          open("/home/zeux/parts_detector/tless_results.json", "w"), indent=1)
