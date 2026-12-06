# parts-identification

Find, identify, and (optionally) estimate the 6-DoF pose of known rigid parts from a single RGB-D camera
(e.g. Intel RealSense D435-class). No object detector is trained: a part is recognized by matching against
a small photographed reference gallery, with depth used for geometric verification, not fed in as a 4th
image channel.

Built for a real target — 9 manufacturing parts (gears, pins, a nut, connectors), ≥99% identification
precision in <100 ms, with very little labelled data. **Current measured status is below that target; see
[Results](#results) and `AGENT.md` for the full, honest account, including fixes that were tried and
falsified.** No real RealSense camera or the actual target parts were available while building this —
everything below was tested against a real but different RGB-D dataset (see [Data](#data)).

## Model architecture

Five pipeline stages, each an abstract interface with one swappable implementation (Dependency Inversion —
a concrete stage can be replaced without touching the others):

```
(rgb, depth, camera intrinsics)
        │
        ▼
┌───────────────────┐   RANSAC-free, deterministic table-plane removal (iteratively-
│   ObjectFinder     │   trimmed least-squares SVD fit) + watershed split of touching
│  DepthPlaneFinder  │   parts (seeded by local peaks of edge-distance + height)
└─────────┬─────────┘
          │ candidate regions (mask, bbox, height map, plane normal)
          ▼
┌───────────────────┐   DINOv2-small (22.1M params, frozen, pretrained) appearance
│    Describer       │   embedding of the masked crop, + depth-derived geometry:
│  DinoV2Describer   │   3-D size, position, in-plane yaw
└─────────┬─────────┘
          │ + embedding, geometry, xyz, yaw
          ▼
┌───────────────────┐   cosine similarity to gallery crops (appearance) blended with
│    Identifier       │   a size-plausibility score (depth gate), plus an absolute
│ GalleryIdentifier  │   "is this even a known part" floor (rejects junk/background)
└─────────┬─────────┘
          │ + class, score, margin
          ▼
┌───────────────────┐   accept iff score ≥ T, margin ≥ M, enough valid depth, not
│     Decider         │   touching the frame border -- T, M are calibrated (grid search
│ ThresholdDecider   │   for a target precision on held-out data), never hand-picked
└─────────┬─────────┘
          │ + accepted, reasons
          ▼
┌───────────────────┐   geometric pose from depth alone (any class, no CAD needed,
│  PoseEstimator      │   assumes a stable flat resting face) OR CAD-mesh-refined
│ Flat-rest / ICP    │   pose via point-to-plane ICP (arbitrary orientation, needs a
└───────────────────┘   mesh per class) -- only for accepted detections
```

One object (`Region`) carries all of this through the pipeline. The whole thing is orchestrated by one
class, `PartsDetector` (a Template Method: the five-step order is fixed, each step's behavior is injected):

```python
from partsid.pipeline import build_detector

detector = build_detector("gallery.npz", mesh_dir="cad_meshes/")   # mesh_dir optional
for region in detector.process(rgb, depth, K):
    if region.accepted:
        print(region.class_name, region.score, region.xyz_mm, region.pose)
```

See `partsid/interfaces.py` for the five abstract contracts and `partsid/pipeline.py` for the orchestrator
and the `build_detector()` factory. `AGENT.md` has the full build log: every bug found, every fix tried
(including ones that didn't work, and why), with real measured numbers for each.

### Model size

| Component | Parameters | Learned? |
|---|---|---|
| DINOv2-small (appearance embedding) | 22.1M | Pretrained, frozen — not fine-tuned |
| Everything else (plane fit, watershed split, geometry, gallery matching, thresholds, ICP) | 0 | Classical algorithms |

## Training

**There is no training step in the usual sense** — no backpropagation, no loss function, no labelled
training set in the deep-learning meaning of the word. This is deliberate: the target has very little
labelled data available (tens of photos per part, not thousands), so the design avoids needing a trained
detector at all:

1. **The only neural network (DINOv2) is used exactly as released** — pretrained on general images,
   never fine-tuned on these parts. It supplies a general-purpose appearance embedding; the parts'
   identities come from comparing against reference photos, not from anything learned about these
   specific parts.
2. **"Building the model" means building a gallery** (`build_gallery()` in `partsid/core.py`): take ~15–20
   real photos per part, run them through the same find→describe steps as inference, and store each
   photo's embedding + measured size as a reference. No gradient descent — it's closer to a lookup table
   than a trained classifier.
3. **"Tuning the model" means calibrating two thresholds** (`calibrate()`): a grid search over the accept
   score and confidence-margin thresholds on a held-out calibration set, chosen to hit a target precision.
   Again, not training — a 2-parameter search, not a model being fit.

This keeps the system usable with a handful of photos per new part, at the cost of accuracy ceiling — see
[Results](#results). One of the next-step recommendations (see `AGENT.md`) is fine-tuning a small metric-
learning head on top of the frozen DINOv2 embedding using the existing gallery photos, which would be the
first real training step in this project; it has not been implemented yet.

## Results

Measured on `bop-benchmark/tless` (real RGB-D photos, real industrial parts, CC-BY-4.0 — used because no
RealSense or the actual target parts were available; see `AGENT.md` for the full dataset note and the
scene-split methodology used to avoid leakage between gallery/calibration/test).

| Metric | Value | Target |
|---|---|---|
| Precision (held-out, 527 real part instances) | 68.2% (95% CI 62.5–73.4%) | 99% — **not met** |
| Coverage (share of candidates accepted at all) | 3.6% | — |
| Latency, median / p95 / max | 115 ms / 167 ms / 636 ms | <100 ms — **median close, tail reduced but not met** |
| 6-DoF pose: rotation error, symmetry-aware (ICP, 112 matched detections) | median 33.8° (raw, symmetry-naive: 108.7°) | — **improved, still not production-ready** |
| 6-DoF pose: translation error | median 24.2 mm | — improved from 48.1 mm after fixing a silent-failure bug |

`AGENT.md` has the complete, dated account: every bug found and fixed (a non-deterministic plane fit, a
latency cliff on cluttered scenes, ICP silently reporting a pose when it hadn't actually converged, and a
rotation-error metric that ignored real part symmetry — each with a measured before/after), the fixes
attempted to close the accuracy gap (one, mesh-shape-verified identification, was tried and **falsified**
— it made precision slightly worse and latency catastrophically worse, and that finding is recorded so
it isn't retried blindly), and what's recommended to try next.

## Data

`bop_tless/` (not included in this repo — see `.gitignore`) is the BOP T-LESS dataset, downloaded from
`huggingface.co/datasets/bop-benchmark/tless`, CC-BY-4.0. Real industrial parts photographed with a real
PrimeSense RGB-D sensor (same sensor class as RealSense). Used as a stand-in for the actual target parts
and camera, neither of which were available while building this.

## Status / what's not done

- Never run on the actual target parts or a real RealSense camera.
- Precision and latency targets both unmet (see Results).
- 6-DoF pose estimation is not currently reliable (see Results) — don't depend on it as built.
- `cli.py`'s real-camera commands (`capture`/`run`) are written against the `pyrealsense2` API but never
  exercised against physical hardware.

Full detail, including things specifically **not** to re-try (and why), is in `AGENT.md`.
