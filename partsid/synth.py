"""Simulated top-down RealSense bench: RGB + depth of 9 part types on a table.
Toy parts (not your real CAD). Depth is light-independent; RGB changes with lighting."""
import numpy as np, cv2

H, W = 480, 848          # depth resolution
FX = 424.0
CAM_MM = 350.0           # camera height above table
MM = CAM_MM / FX         # mm per pixel at table level

# name, kind, dims(mm), height(mm), BGR colour, metal
PARTS = [
    ("gear_large",   "gear",  (18, 16), 6.0,  (170, 175, 180), True),
    ("gear_small",   "gear",  (10, 10), 6.0,  (170, 175, 180), True),
    ("usbc",         "rect",  (12, 6.5), 4.0, (190, 190, 195), True),
    ("nut",          "hex",   (6.5, 3), 5.0,  (150, 160, 175), True),
    ("wp_connector", "circle", (9, 0), 14.0,  (40, 40, 45),    False),
    ("pin_rect_s",   "rect",  (8, 3), 3.0,    (185, 190, 195), True),
    ("pin_rect_l",   "rect",  (16, 4), 3.5,   (185, 190, 195), True),
    ("pin_round_s",  "circle", (3, 0), 8.0,   (60, 150, 200),  False),
    ("pin_round_l",  "circle", (5, 0), 12.0,  (60, 150, 200),  False),
]
NAMES = [p[0] for p in PARTS]


def outline(kind, dims):
    """Part outline in mm around its centre."""
    a, b = dims
    if kind == "rect":
        return np.array([[-a / 2, -b / 2], [a / 2, -b / 2], [a / 2, b / 2], [-a / 2, b / 2]], np.float32)
    if kind == "circle":
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        return np.stack([a * np.cos(t), a * np.sin(t)], 1).astype(np.float32)
    if kind == "hex":
        t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        return np.stack([a * np.cos(t), a * np.sin(t)], 1).astype(np.float32)
    if kind == "gear":
        n = int(b); r = a
        t = np.linspace(0, 2 * np.pi, n * 8, endpoint=False)
        rr = np.where(np.sin(t * n) > 0, r, r * 0.84)
        return np.stack([rr * np.cos(t), rr * np.sin(t)], 1).astype(np.float32)


def render(rng, n_parts=(3, 6), light=(0.6, 1.0), cls_pool=None, min_gap=4.0, hard=False):
    """Returns rgb, depth_mm (0 = missing), list of dict(cls, mask, centre)."""
    hmap = np.zeros((H, W), np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    # table: warm grey with texture
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6) * 6
    rgb[:] = np.array([115, 125, 135], np.float32) + tex[..., None]
    gain = rng.uniform(*light)
    tint = rng.uniform(0.85, 1.15, 3)
    objs, placed = [], []
    k = rng.integers(*n_parts)
    pool = cls_pool if cls_pool is not None else list(range(len(PARTS)))
    tries = 0
    while len(objs) < k and tries < 200:
        tries += 1
        ci = int(rng.choice(pool))
        name, kind, dims, hgt, col, metal = PARTS[ci]
        pts = outline(kind, dims)
        if hard:                                  # part-to-part size variation (+-7 %) and placement closer together
            pts = pts * rng.uniform(0.93, 1.07); hgt = hgt * rng.uniform(0.93, 1.07)
        rad = float(np.abs(pts).max() * 1.5) + min_gap
        c = np.array([rng.uniform(40, W - 40), rng.uniform(40, H - 40)])
        if any(np.hypot(*(c - p[0])) < (rad + p[1]) / MM for p in placed):
            continue
        placed.append((c, rad))
        th = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
        poly = (pts @ R.T) / MM + c
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [poly.astype(np.int32)], 1)
        if kind == "hex":                                   # nut hole
            cv2.circle(m, tuple(c.astype(int)), int(dims[1] / MM), 0, -1)
        mb = m.astype(bool)
        hmap[mb] = hgt
        # appearance
        yy, xx = np.mgrid[0:H, 0:W]
        ph = rng.uniform(0, 2 * np.pi)
        ramp = 0.5 + 0.5 * np.sin((xx * np.cos(th) + yy * np.sin(th)) / (3.0 if metal else 12.0) + ph)
        base = np.array(col, np.float32)
        spec = (ramp * (70 if metal else 15))[..., None]
        rgb[mb] = (base + spec)[mb]
        edge = mb & ~cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        rgb[edge] *= 0.6
        objs.append(dict(cls=ci, mask=mb, centre=c, metal=metal))
    rgb = np.clip(rgb * gain * tint + rng.normal(0, 4 + 6 * (1 - min(gain, 1)), rgb.shape), 0, 255)
    # depth: active IR, independent of light. noise + holes on shiny parts / edges
    depth = CAM_MM - hmap + rng.normal(0, 1.2 if hard else 0.5, hmap.shape)
    for o in objs:
        mk = o["mask"].astype(np.uint8)
        ring = cv2.dilate(mk, np.ones((5, 5), np.uint8)).astype(bool) & ~cv2.erode(mk, np.ones((3, 3), np.uint8)).astype(bool)
        depth[ring & (rng.random(ring.shape) < 0.5)] = 0
        if o["metal"]:
            depth[o["mask"] & (rng.random(mk.shape) < (0.45 if hard else 0.20))] = 0
    depth[rng.random(depth.shape) < 0.002] = 0
    return rgb.astype(np.uint8), depth.astype(np.float32), objs
