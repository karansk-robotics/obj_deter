import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np, cv2
from .core import Config, Detector, Gallery, Intrinsics, build_gallery, calibrate, load_frame, save_frame, wilson


# ------------------------------------------------------------------ capture
def cmd_capture(a):
    from .camera import RealSenseCamera
    cam = RealSenseCamera(a.width, a.height, laser_mw=a.laser, lock=a.lock)
    det_cfg = Config()
    out = Path(a.data) / a.split / a.cls; out.mkdir(parents=True, exist_ok=True)
    k = len(list(out.glob("*.npz")))
    print(f"Capturing {a.n} frames of '{a.cls}' into {out}\n"
          "Place 1-3 parts of this ONE type, spaced >= 2 cm apart. Move/rotate/flip them between shots. Enter = capture, q = stop.")
    try:
        for i in range(a.n):
            if input(f"[{i + 1}/{a.n}] ready? ").strip().lower() == "q": break
            rgb, depth, K = cam.grab()
            valid = float((depth > 0).mean())
            f = out / f"{k + i:03d}.npz"; save_frame(f, rgb, depth, K); cv2.imwrite(str(f.with_suffix(".png")), rgb)
            print(f"   saved {f.name}  valid depth {valid:.0%}" + ("  <- low, check distance/lighting/emitter" if valid < 0.6 else ""))
    finally:
        cam.close()


# ------------------------------------------------------------------ build / calibrate
def cmd_build(a):
    build_gallery(Detector(cfg=Config()), a.data + "/gallery" if not a.src else a.src, a.out)


def cmd_calibrate(a):
    det = Detector(a.gallery)
    res = calibrate(det, a.src or a.data + "/test", a.target)
    if res: det.gallery.save(a.gallery); print(f"thresholds written into {a.gallery}")


# ------------------------------------------------------------------ run
def draw(rgb, dets):
    vis = rgb.copy()
    for d in dets:
        x, y, w, h = d.bbox; col = (0, 200, 0) if d.accepted else (0, 140, 255)
        cv2.rectangle(vis, (x - 3, y - 3), (x + w + 3, y + h + 3), col, 2)
        t = f"{d.name} {d.score:.2f}" + ("" if d.accepted else " ?")
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x - 3, y - th - 12), (x - 3 + tw + 4, y - 4), (0, 0, 0), -1)
        cv2.putText(vis, t, (x - 1, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return vis


def decide_with_retries(det, cam, retries):
    """PICK if accepted; otherwise re-capture up to `retries` times; still unsure -> OPERATOR. Output only: no robot is driven."""
    rgb, depth, K = cam.grab()
    cur = det.identify(rgb, depth, K); last = rgb
    final = [(d, "PICK" if d.accepted else None) for d in cur]
    for k in range(retries):
        if all(s for _, s in final): break
        rgb, depth, K = cam.grab(); last = rgb
        new = det.identify(rgb, depth, K)
        for i, (d, s) in enumerate(final):
            if s: continue
            near = [n for n in new if np.hypot(n.xyz_mm[0] - d.xyz_mm[0], n.xyz_mm[1] - d.xyz_mm[1]) < 6]
            if near and near[0].accepted: final[i] = (near[0], "PICK")
            elif near: final[i] = (near[0], None)
    return [(d, s or "OPERATOR") for d, s in final], last


def cmd_run(a):
    det = Detector(a.gallery)
    if a.replay:
        from .camera import ReplayCamera; cam = ReplayCamera(a.replay)
    else:
        from .camera import RealSenseCamera; cam = RealSenseCamera(a.width, a.height, laser_mw=a.laser, lock=a.lock)
    out = Path(a.out) if a.out else None
    if out: out.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        while True:
            t0 = time.perf_counter()
            res, img = decide_with_retries(det, cam, a.retries)
            ms = (time.perf_counter() - t0) * 1000
            print(f"\nframe {n}: {len(res)} object(s), {ms:.0f} ms")
            for d, s in res:
                print(f"  {s:8s} {d.name:14s} score {d.score:.2f} margin {d.margin:.2f}  xyz(mm) {d.xyz_mm}  yaw {d.yaw_deg:5.1f}  size {d.size_mm}"
                      + (f"  [{', '.join(d.reasons)}]" if d.reasons else ""))
            if a.json: print(json.dumps([dict(status=s, **d.__dict__) for d, s in res]))
            if out: cv2.imwrite(str(out / f"frame{n:04d}.png"), draw(img, [d for d, _ in res]))
            n += 1
            if a.once or (a.replay and n >= len(cam.files)): break
            time.sleep(a.period)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


# ------------------------------------------------------------------ selftest / validation (simulated bench)
def _validate(det, synth, hard, light, n, seed, T=None, M=None):
    rng = np.random.default_rng(seed); gt_n = ok_all = acc = acc_ok = found = 0
    K = Intrinsics(synth.FX, synth.FX, synth.W / 2, synth.H / 2, synth.W, synth.H)
    for _ in range(n):
        rgb, depth, gt = synth.render(rng, light=light, hard=hard); gt_n += len(gt)
        for o in det.describe(rgb, depth, K):
            best, c = 0, None
            for t in gt:
                iou = (o["mask"] & t["mask"]).sum() / (o["mask"] | t["mask"]).sum()
                if iou > best: best, c = iou, t["cls"]
            b, sc, mg, reasons, _ = det.verdict(o, T, M)
            right = best >= 0.5 and det.gallery.names[b] == synth.NAMES[c]
            found += best >= 0.5; ok_all += right
            if not reasons: acc += 1; acc_ok += right
    return dict(gt=gt_n, found=found, ident=ok_all, accepted=acc, accepted_right=acc_ok)


def cmd_selftest(a):
    from . import synth
    root = Path(a.dir)
    det0 = Detector(cfg=Config())
    print(f"device: {det0.dev}   (simulated RealSense bench; NOT your real parts)")
    for hard in (False, True):
        mode = "hard" if hard else "easy"; d = root / mode
        shutil.rmtree(d, ignore_errors=True)
        rng = np.random.default_rng(1 if not hard else 2)
        K = Intrinsics(synth.FX, synth.FX, synth.W / 2, synth.H / 2, synth.W, synth.H)
        for split, n in (("gallery", 15), ("calib", 20)):
            for ci, nm in enumerate(synth.NAMES):
                (d / split / nm).mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    rgb, depth, _ = synth.render(rng, n_parts=(1, 3), light=(0.6, 1.0), cls_pool=[ci], hard=hard)
                    save_frame(d / split / nm / f"{i:03d}.npz", rgb, depth, K)
        print(f"\n===== {mode.upper()} simulation =====\nbuild gallery (15 scenes/part):")
        gal = build_gallery(det0, d / "gallery", d / "gallery.npz")
        det = Detector(gal); print("calibrate thresholds on a separate calibration set (20 scenes/part):")
        if calibrate(det, d / "calib", 0.99): det.gallery.save(d / "gallery.npz")      # persist the thresholds, as `partsid calibrate` does
        print("\nHELD-OUT test: mixed scenes, new random seed, never used for the gallery or the thresholds")
        print(f"{'lighting':24s}{'objects':>8s}{'found':>8s}{'ident.acc':>11s}{'acts on':>9s}{'precision (95% CI)':>26s}{'wrong picks':>13s}")
        for li, (nm, lt) in enumerate((("normal", (0.6, 1.0)), ("dark (x0.25-0.45)", (0.25, 0.45)), ("very bright (x1.6-2.2)", (1.6, 2.2)))):
            r = _validate(det, synth, hard, lt, a.scenes, 1000 + li)
            lo, hi = wilson(r["accepted_right"], r["accepted"])
            prec = r["accepted_right"] / max(1, r["accepted"])
            print(f"{nm:24s}{r['gt']:8d}{r['found']:8d}{r['ident'] / max(1, r['found']):11.1%}{r['accepted'] / max(1, r['gt']):9.1%}"
                  f"{prec:12.1%} ({lo:.1%}-{hi:.1%}){r['accepted'] - r['accepted_right']:9d}")
        if not a.keep: shutil.rmtree(d / "calib", ignore_errors=True)
    print("\nreplay demo through the same `run` path:")
    sys.argv = ["partsid", "run", "--gallery", str(root / "hard/gallery.npz"), "--replay", str(next((root / "hard/gallery/nut").glob("*.npz"))), "--out", str(root / "out")]
    main()


def main():
    p = argparse.ArgumentParser(prog="partsid", description="Parts identification from one RealSense: find (depth) -> describe (DINOv2 + size) -> identify (gallery) -> decide")
    s = p.add_subparsers(dest="cmd", required=True)
    cam = lambda q: [q.add_argument("--width", type=int, default=848), q.add_argument("--height", type=int, default=480),
                     q.add_argument("--laser", type=float, default=150, help="IR projector power, mW"), q.add_argument("--lock", action="store_true", help="freeze exposure/gain/white balance at the warmed-up values")]
    q = s.add_parser("capture", help="photograph parts for the gallery or the test set"); cam(q)
    q.add_argument("--split", choices=["gallery", "test"], required=True); q.add_argument("--cls", required=True, help="part name, e.g. nut")
    q.add_argument("--n", type=int, default=15); q.add_argument("--data", default="data"); q.set_defaults(f=cmd_capture)
    q = s.add_parser("build", help="data/gallery -> gallery.npz"); q.add_argument("--data", default="data"); q.add_argument("--src"); q.add_argument("--out", default="gallery.npz"); q.set_defaults(f=cmd_build)
    q = s.add_parser("calibrate", help="choose accept thresholds on data/test"); q.add_argument("--gallery", default="gallery.npz"); q.add_argument("--data", default="data")
    q.add_argument("--src"); q.add_argument("--target", type=float, default=0.99); q.set_defaults(f=cmd_calibrate)
    q = s.add_parser("run", help="identify parts live or from saved frames"); cam(q)
    q.add_argument("--gallery", default="gallery.npz"); q.add_argument("--replay", help="a .npz frame or a folder of them (no camera needed)")
    q.add_argument("--retries", type=int, default=3); q.add_argument("--once", action="store_true"); q.add_argument("--period", type=float, default=1.0)
    q.add_argument("--out", help="folder for annotated PNGs"); q.add_argument("--json", action="store_true"); q.set_defaults(f=cmd_run)
    q = s.add_parser("selftest", help="validate the whole pipeline on a simulated bench, with confidence intervals")
    q.add_argument("--dir", default="data_sim"); q.add_argument("--scenes", type=int, default=100); q.add_argument("--keep", action="store_true"); q.set_defaults(f=cmd_selftest)
    a = p.parse_args(); a.f(a)
