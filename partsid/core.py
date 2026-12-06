"""Find -> Describe -> Identify -> Decide. No training: depth geometry + pretrained DINOv2 + a reference gallery."""
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
import numpy as np, cv2


# ---------------------------------------------------------------- data types
@dataclass
class Intrinsics:
    fx: float; fy: float; cx: float; cy: float; width: int; height: int


@dataclass
class Config:
    model: str = "facebook/dinov2-small"
    min_height_mm: float = 1.5      # a region must stand this far above the table
    min_area_px: int = 14
    max_regions_per_frame: int = 30  # caps worst-case latency on cluttered scenes; see describe()
    plane_tol_mm: float = 1.5
    w_app: float = 0.85             # appearance is the stronger signal in practice: see w_size note
    w_size: float = 0.15            # size is mainly a GATE (min_size_score); a small weight stops it rescuing
                                     # a weak appearance match just because a wrong-identity guess happens to be
                                     # close in size -- found empirically: the size sub-score averaged HIGHER on
                                     # wrong detections than correct ones when weighted at 0.3
    tol_rel: float = 0.07            # size tolerance (tightened): 7 % of the part size ...
    tol_abs_mm: float = 0.5          # ... plus 0.5 mm
    min_valid_frac: float = 0.30    # share of the region that must have real depth readings
    min_size_score: float = 0.20    # the depth gate: measured size must plausibly match the chosen part
    min_app_floor: float = 0.75     # ABSOLUTE floor on the best single appearance match, any class: below this
                                     # the object isn't confidently ANY known part, no matter how it ranks among
                                     # them -- without this, background/clutter/mis-split fragments always get
                                     # force-matched to whichever of the 9 known parts scores least-badly
    T: float = 0.60                 # accept if combined score >= T ...
    M: float = 0.05                 # ... and the lead over the 2nd-best part >= M  (set by `calibrate`)
    split_touching: bool = True     # watershed-split a blob of several touching parts into separate regions
    split_peak_win_px: int = 15     # a local peak must be the tallest point within this window to seed a part
    split_min_peak_px: float = 3.0  # ignore peaks closer than this (in distance-transform px) to the blob's edge


@dataclass
class Detection:
    name: str; score: float; margin: float; accepted: bool; reasons: list
    bbox: tuple; xyz_mm: tuple; yaw_deg: float; size_mm: tuple
    runner_up: str = ""


def save_frame(path, rgb, depth, K):
    np.savez_compressed(path, rgb=rgb, depth=depth.astype(np.float32),
                        intr=np.array([K.fx, K.fy, K.cx, K.cy, K.width, K.height], np.float64))


def load_frame(path):
    z = np.load(path); i = z["intr"]
    return z["rgb"], z["depth"], Intrinsics(float(i[0]), float(i[1]), float(i[2]), float(i[3]), int(i[4]), int(i[5]))


# ---------------------------------------------------------------- gallery
class Gallery:
    def __init__(self, emb, geo, labels, names, cfg: Config):
        self.emb, self.geo, self.lab, self.names, self.cfg = np.asarray(emb), np.asarray(geo), np.asarray(labels), list(names), cfg
        self.n = len(self.names)
        self.empty = np.array([not (self.lab == c).any() for c in range(self.n)])   # a class with 0 gallery photos
        if self.empty.any():
            import warnings
            warnings.warn(f"gallery has 0 photos for: {[self.names[c] for c in range(self.n) if self.empty[c]]}"
                           " -- these classes can never be identified until photos are added")
        self.mu = np.stack([self.geo[self.lab == c].mean(0) if not self.empty[c] else np.zeros(self.geo.shape[1]) for c in range(self.n)])
        self.sd = np.stack([self.geo[self.lab == c].std(0) if not self.empty[c] else np.ones(self.geo.shape[1]) for c in range(self.n)])

    def scores(self, e, g):
        c = self.cfg
        sims = e @ self.emb.T
        # a class with no gallery photos must never win a NaN/argsort fight with real classes: pin it to -1 (lowest possible)
        app = np.array([-1.0 if self.empty[k] else np.sort(sims[self.lab == k])[-3:].mean() for k in range(self.n)])
        tol = np.maximum(c.tol_rel * self.mu + c.tol_abs_mm, 2.5 * self.sd)
        size = np.exp(-0.5 * (((g - self.mu) / tol) ** 2).sum(1))
        size[self.empty] = 0.0
        best_any = float(sims.max()) if sims.size else -1.0   # best match to any SINGLE gallery photo of any class,
        return c.w_app * app + c.w_size * size, app, size, best_any  # not the per-class top-3 average: used as an
                                                                       # absolute "is this a known part at all?" floor

    def save(self, path):
        np.savez_compressed(path, emb=self.emb, geo=self.geo, lab=self.lab, names=np.array(self.names), cfg=json.dumps(asdict(self.cfg)))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Gallery(z["emb"], z["geo"], z["lab"], [str(x) for x in z["names"]], Config(**json.loads(str(z["cfg"]))))


# ---------------------------------------------------------------- detector
class Detector:
    def __init__(self, gallery=None, cfg=None, device=None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.gallery = Gallery.load(gallery) if isinstance(gallery, (str, Path)) else gallery
        self.cfg = self.gallery.cfg if self.gallery else (cfg or Config())
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.dev == "cuda"
        m = AutoModel.from_pretrained(self.cfg.model).to(self.dev).eval()
        self.dino = m.half() if self.half else m
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    # ---- stage 1: FIND
    def height_map(self, depth, K):
        v, u = np.nonzero(depth > 0)
        if len(v) < 1000:
            raise RuntimeError("almost no valid depth pixels: check camera, range (>=0.28 m for D435) and emitter")
        z = depth[v, u].astype(np.float64)
        P = np.stack([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z], 1)
        # Deterministic, iteratively-trimmed least-squares plane fit (closed-form SVD, no RANSAC): the previous
        # open3d.segment_plane (RANSAC) was UNSEEDED and its internal OpenMP reduction is thread-order-dependent,
        # so the identical frame gave 70, 74, 72 regions across 3 back-to-back calls -- a real correctness bug,
        # not sampling noise (found verifying the SOLID refactor's equivalence against this same method). This
        # replacement is also faster: a few SVDs on <=30k points vs. 300 random-sample RANSAC iterations.
        pts = P[:: max(1, len(P) // 30000)]
        n_total = len(pts); keep = np.ones(n_total, bool)
        for _ in range(3):
            c0 = pts.mean(0)
            _, _, Vt = np.linalg.svd(pts - c0, full_matrices=False)
            n = Vt[-1] / np.linalg.norm(Vt[-1])
            d = -float(n @ c0)
            resid = pts @ n + d
            scale = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 0.3)
            new_keep = np.abs(resid) < max(3.0 * scale, self.cfg.plane_tol_mm)
            if new_keep.sum() < 50 or new_keep.all(): break
            pts = pts[new_keep]
        inl_frac = len(pts) / n_total
        if d < 0: n, d = -n, -d                      # normal points at the camera: height > 0 is above the table
        self._last_plane = (n, d)                    # side-channel for PoseEstimator (see finders.DepthPlaneFinder):
                                                       # the table normal is scene-level, not per-region, so it's
                                                       # cached here rather than recomputed or threaded through Region
        hm = np.full(depth.shape, -1.0, np.float32); hm[v, u] = P @ n + d
        return hm, inl_frac

    def find(self, depth, K):
        raw, frac = self.height_map(depth, K)
        ok = (raw > -1).astype(np.float32)               # smooth over valid pixels only (normalised convolution) to beat depth noise
        num = cv2.GaussianBlur(np.where(ok > 0, raw, 0).astype(np.float32), (0, 0), 1.0)
        den = cv2.GaussianBlur(ok, (0, 0), 1.0)
        hm = np.where(den > 0.3, num / np.maximum(den, 1e-3), -1).astype(np.float32)
        base = hm[(hm > -1) & (np.abs(hm) < 3.0)]
        sigma = 1.4826 * float(np.median(np.abs(base - np.median(base)))) if base.size > 1000 else 0.3
        thr = max(self.cfg.min_height_mm, 4.0 * sigma)   # never fire on the table's own noise
        cand = (hm > thr).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))   # closes holes in the mask only, never in depth
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        out = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < self.cfg.min_area_px: continue
            blob = lab == i
            for m, bbox in (self._split(blob, hm) if self.cfg.split_touching else [(blob, tuple(int(x) for x in st[i, :4]))]):
                if m.sum() < self.cfg.min_area_px: continue
                out.append(dict(mask=m, hm=hm, depth=depth, K=K, plane_frac=frac, bbox=bbox))
        return out

    def _split(self, blob, hm):
        """Separate several touching parts inside one connected blob: seed watershed with local peaks of
        (distance-from-edge + height), so parts that touch but differ in position or height still split apart."""
        from scipy.ndimage import maximum_filter, label as ndlabel
        dist = cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 5)
        relief = dist + 0.5 * np.where(blob, hm, 0)                      # distance from edge, nudged by height
        w = self.cfg.split_peak_win_px
        is_peak = (relief == maximum_filter(relief, size=w)) & (dist > self.cfg.split_min_peak_px) & blob
        seeds, n_seeds = ndlabel(is_peak)
        if n_seeds <= 1:
            x, y, w_, h_ = cv2.boundingRect(blob.astype(np.uint8))
            return [(blob, (x, y, w_, h_))]
        markers = np.zeros(blob.shape, np.int32)
        markers[~blob] = 1                                                # background
        for k in range(1, n_seeds + 1): markers[seeds == k] = k + 1
        img3 = cv2.cvtColor(cv2.normalize(relief, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.watershed(img3, markers)
        out = []
        for k in range(2, n_seeds + 2):
            m = (markers == k) & blob
            if not m.any(): continue
            x, y, w_, h_ = cv2.boundingRect(m.astype(np.uint8))
            out.append((m, (x, y, w_, h_)))
        return out

    # ---- stage 2: DESCRIBE
    @staticmethod
    def geometry(o):
        m = o["mask"]; K = o["K"]
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
        valid = m & (o["depth"] > 0)
        z = float(np.median(o["depth"][valid])) if valid.any() else 0.0
        s = z / K.fx                                                     # mm per pixel at the part's own depth
        hv = o["hm"][valid & (o["hm"] > 0)]
        height = float(np.percentile(hv, 90)) if len(hv) else 0.0
        ys, xs = np.nonzero(m)
        u, v = xs.mean(), ys.mean()
        xyz = ((u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z)
        yaw = ang if w >= h else ang + 90.0
        return np.array([max(w, h) * s, min(w, h) * s, height], np.float32), xyz, float(yaw % 180), float(valid.sum() / m.sum())

    def embed(self, rgb, masks):
        torch = self.torch; H, W = rgb.shape[:2]; crops = []
        for m in masks:
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            s = max(y1 - y0, x1 - x0) + 6; cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            c = np.full((s, s, 3), 128, np.uint8)
            yy, xx = cy - s // 2, cx - s // 2
            sy0, sx0, sy1, sx1 = max(yy, 0), max(xx, 0), min(yy + s, H), min(xx + s, W)
            patch = rgb[sy0:sy1, sx0:sx1].copy(); patch[~m[sy0:sy1, sx0:sx1]] = 128
            c[sy0 - yy:sy1 - yy, sx0 - xx:sx1 - xx] = patch
            crops.append(cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC))
        x = torch.from_numpy(np.stack(crops)).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        with torch.no_grad():
            e = self.dino(pixel_values=x.half() if self.half else x).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

    def describe(self, rgb, depth, K):
        objs = self.find(depth, K)
        if not objs: return []
        if len(objs) > self.cfg.max_regions_per_frame:
            # On a cluttered real scene, watershed can produce dozens of candidate regions (measured: one
            # real frame gave 52, of which the 2 actual target parts ranked 4th and 6th by area -- the rest
            # was over-segmentation/small distractor fragments). Describing+identifying every one of them is
            # where the latency tail comes from (one such frame: 779 ms, of which 387 ms was just DINOv2 on
            # all 52 crops). Keeping only the largest N is safe in practice (real parts are rarely the
            # smallest things in frame) and bounds worst-case latency regardless of how cluttered a scene is.
            objs = sorted(objs, key=lambda o: -o["mask"].sum())[: self.cfg.max_regions_per_frame]
        E = self.embed(rgb, [o["mask"] for o in objs])
        for o, e in zip(objs, E):
            o["emb"] = e
            o["geo"], o["xyz"], o["yaw"], o["valid_frac"] = self.geometry(o)
            ys, xs = np.nonzero(o["mask"])
            o["border"] = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= K.width - 2 or ys.max() >= K.height - 2
        return objs

    # ---- stage 3 + 4: IDENTIFY and DECIDE
    def verdict(self, o, T=None, M=None):
        G, c = self.gallery, self.cfg
        s, app, size, best_any = G.scores(o["emb"], o["geo"])
        order = np.argsort(s)[::-1]; b, r = int(order[0]), int(order[1])
        margin = float(s[b] - s[r]); reasons = []
        if s[b] < (c.T if T is None else T): reasons.append("low_score")
        if margin < (c.M if M is None else M): reasons.append("ambiguous")
        if size[b] < c.min_size_score: reasons.append("size_mismatch")
        if best_any < c.min_app_floor: reasons.append("not_a_known_part")
        if o["valid_frac"] < c.min_valid_frac: reasons.append("sparse_depth")
        if o["border"]: reasons.append("touches_image_border")
        return b, float(s[b]), margin, reasons, G.names[r]

    def identify(self, rgb, depth, K):
        out = []
        for o in self.describe(rgb, depth, K):
            b, sc, mg, reasons, ru = self.verdict(o)
            out.append(Detection(self.gallery.names[b], sc, mg, not reasons, reasons, o["bbox"],
                                 tuple(round(float(v), 1) for v in o["xyz"]), round(o["yaw"], 1),
                                 tuple(round(float(v), 1) for v in o["geo"]), ru))
        return out


# ---------------------------------------------------------------- dataset helpers
def iter_split(root):
    root = Path(root)
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.npz")):
            yield d.name, f


def build_gallery(det, data_dir, out, log=print):
    names = [d.name for d in sorted(Path(data_dir).iterdir()) if d.is_dir()]
    E, G, L = [], [], []
    for cname, f in iter_split(data_dir):
        rgb, depth, K = load_frame(f)
        objs = [o for o in det.describe(rgb, depth, K)
                if not o["border"] and o["valid_frac"] >= det.cfg.min_valid_frac and o["geo"][2] >= det.cfg.min_height_mm * 1.5]
        if not objs: log(f"  warning: no usable object in {f}"); continue
        if len(objs) > 6: log(f"  warning: {len(objs)} regions in {f} (expected 1-3 parts): keeping the 6 tallest"); objs = sorted(objs, key=lambda o: -o["geo"][2])[:6]
        for o in objs: E.append(o["emb"]); G.append(o["geo"]); L.append(names.index(cname))
    E, G, L = np.stack(E), np.stack(G), np.array(L)
    gal = Gallery(E, G, L, names, det.cfg)
    for k, nm in enumerate(names):
        cnt = int((L == k).sum()); sims = E[L == k] @ E[L == k].mean(0)
        low = int((sims / np.linalg.norm(E[L == k].mean(0)) < 0.6).sum())
        log(f"  {nm:16s} {cnt:3d} crops  size(mm) {np.round(gal.mu[k], 1)}" + (f"  <- {low} look unlike the rest, check these photos" if low else ""))
    gal.save(out); log(f"saved gallery -> {out}")
    return gal


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def calibrate(det, data_dir, target=0.99, log=print):
    rows = []
    for cname, f in iter_split(data_dir):
        rgb, depth, K = load_frame(f)
        for o in det.describe(rgb, depth, K):
            b, sc, mg, reasons, _ = det.verdict(o, T=-9, M=-9)
            rows.append((det.gallery.names[b] == cname, sc, mg, [r for r in reasons if r in ("size_mismatch", "sparse_depth", "touches_image_border")]))
    n = len(rows)
    if n < 100: log(f"  warning: only {n} test objects; a 99 % claim needs several hundred (see Wilson interval below)")
    best = None
    for T in np.linspace(0.3, 0.95, 27):
        for M in (0.0, 0.02, 0.05, 0.08, 0.12, 0.2):
            acc = [(not r[3] and r[1] >= T and r[2] >= M, r[0]) for r in rows]
            a = sum(x for x, _ in acc); ok = sum(x and y for x, y in acc)
            prec = ok / a if a else 0; lo = wilson(ok, a)[0]
            cand = (lo >= target - 0.01 or prec >= target, a / n, prec, T, M, lo)
            if cand[0] and (best is None or cand[1] > best[1]): best = cand
    if best is None:
        log(f"  no thresholds reach {target:.0%} precision on this test set; keeping defaults (send more/better photos)"); return None
    _, cov, prec, T, M, lo = best
    det.gallery.cfg.T, det.gallery.cfg.M = float(T), float(M)
    log(f"  T={T:.2f} M={M:.2f}: acts on {cov:.1%} of objects, precision {prec:.1%} (95% CI lower bound {lo:.1%}), n={n}")
    return dict(T=float(T), M=float(M), coverage=cov, precision=prec, n=n)
