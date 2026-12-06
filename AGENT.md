# Parts identification + 6-DoF pose — agent notes

Read this before touching the code. It records what is real, what is measured, and what is still
unverified, so the next session doesn't re-derive or re-claim things that were already checked.

## What this is

A pipeline that takes an RGB-D frame (colour + depth, e.g. from an Intel RealSense D435-class camera),
finds candidate parts on a table, identifies which of N known parts each one is (matched against a small
photographed "gallery", not a trained classifier), decides whether to trust that identification, and
optionally estimates a 6-DoF pose. Built because the user has 9 real manufacturing parts (gears, pins, a
nut, connectors) and wants ≥99% identification precision in <100 ms with very little labelled data.

**No RealSense or similar depth camera has ever been connected in this project.** The only physical camera
available was an Intel RealSense **ID F450** (a face-authentication module) — confirmed by reading its own
SDK source that it exposes colour only, no depth stream. All real-world testing below used a downloaded
public dataset instead (see "Test data"), not the user's actual parts or camera.

## Current measured state (the numbers that matter)

All numbers are from `eval_tless.py` on **real** RGB-D photos (not simulated), with gallery/calibration/
test scenes hand-assigned to never overlap (see `tless_io.py`). This run includes the determinism fix and
the region-count cap (bugs 5 and 6 below) — precision/accepted/correct are unchanged by the cap (verified:
identical counts before/after), only the latency tail improved:

| Metric | Value |
|---|---|
| Real part instances in held-out scenes | 527 |
| Accepted (passed the gate) | 277 |
| Accepted **and** correctly identified | 189 |
| **Precision** | **68.2%** (95% CI 62.5–73.4%) — **target is 99%, not met** |
| Coverage (share of all candidate regions accepted) | 3.6% |
| Latency (describe, per frame) | median 115 ms, p95 167 ms, p99 189 ms, **max 636 ms** |

**Target status: not met, on either axis.** Precision is ~31 points short of 99%. Latency's median is
close to the 100 ms target; the tail (p95/p99/max) improved substantially after the region-count cap (was
217/286/918 ms) but is still over target — the remaining cost on cluttered frames is the watershed-split
step itself, which runs before the cap applies, not something the cap can fix.

### Real 6-DoF pose accuracy (measured, not claimed)

`verify_pipeline.py` / `pose_video.py` compared `ICPPoseEstimator`'s output against T-LESS's actual
ground-truth poses on 189 matched real detections: **median rotation error 112.7°, median translation
error 48.1 mm**, with ICP frequently failing to converge at all (`fit_error_mm = inf`) and some
translation outliers in the thousands of mm. `pose_video.mp4` shows this visually: on round/symmetric
parts the fitted mesh (green) often lands on a neighboring part or empty background, not the real object;
the one clean case (3° error) was the single least-symmetric part shape tested. **Conclusion: the ICP pose
estimator does not currently produce usable 6-DoF poses on this part family** — don't rely on it without
further work (better rotational-symmetry handling, more restart axes, or a learned pose initializer).

### Fix attempt: mesh-shape-verified identification — tried, falsified

Hypothesis: re-rank ambiguous top-2 identity candidates by ICP fit to their CAD mesh, since DINOv2
confuses visually-similar-but-geometrically-distinct parts (`obj03↔obj04` x12, `obj01↔obj02` x7).
Implemented as `identifiers.MeshVerifiedIdentifier` (a decorator over `GalleryIdentifier`, only invoked
when the base identifier is already ambiguous, to bound cost). **Result on the same held-out set
(`eval_verified.py`): precision 65.0% vs baseline 68.2% (CIs overlap — no real improvement), coverage
dropped 3.1%→1.6%, and p95 latency went from 367 ms to 12.7 SECONDS (max 35.5 s).** Root causes: (1) ICP
is itself unreliable on this part family (see pose numbers above) — using an unreliable signal as a
tie-breaker adds noise, not signal; (2) a real performance bug — the scene point cloud fed to ICP is
unbounded, so a large or imperfectly-split region makes registration catastrophically slow.
**`MeshVerifiedIdentifier` exists in the code but is NOT wired into `build_detector()`'s default path.**

**Update:** the unbounded-scene-points bug (2) above is fixed — `pose._points_from_region` now caps to 1000
points (fixed-seed `np.random.default_rng(0)`, deterministic, same lesson as the plane-fit determinism bug).
Re-measured after the fix: p95 latency 12.7 s → **5.6 s**, max 35.5 s → **13.8 s** — a real ~2.5x
improvement, but **still catastrophically slow**, and precision is still unchanged (65.0%, still not
better than baseline). The point cap was not the only bottleneck: `MeshVerifiedIdentifier._shape_fit_score`
recomputes the target point cloud's normals (`tgt.estimate_normals(...)`) freshly **inside the per-candidate
loop** — once per candidate (up to `top_k=3`) × up to 6 yaw restarts each — instead of once per region. That
redundant recomputation was not fixed, since this path is already falsified on accuracy grounds (root cause
(1) above still holds: ICP itself is unreliable on this part family, confirmed separately by the real 6-DoF
pose numbers) — optimizing a path that doesn't help wasn't judged worth further effort. **Still do not
enable this path.** Better next steps remain: a bigger/fine-tuned appearance model, or cleaner segmentation.

**Do not quote 57%, 77.7%, or 83.4% as current results** — those numbers exist in the chat history but
were all measured *before* the plane-fit determinism bug below was fixed, meaning the detector gave a
different answer each time it ran on the identical frame. Comparisons between those numbers (e.g. "the
touching-parts fix raised precision from 57% to 77.7%") are directionally informative but numerically
confounded with random noise — don't trust the exact deltas.

## Real bugs found and fixed this session (in order)

1. **A gallery class with 0 photos poisoned every other class's score with NaN** (`Gallery.scores`). NumPy's
   `argsort` puts NaN first in descending order, so an empty class could be selected as "best" over real
   matches. Fixed: empty classes get a pinned `-1` score instead of NaN (`core.py`, `Gallery.__init__`/`scores`).
2. **Touching real parts merged into one connected-component blob**, which then couldn't match any single
   part well. Fixed with watershed splitting seeded by local peaks of (distance-from-edge + height)
   (`Detector._split` in `core.py`). This was the single biggest real accuracy problem found.
3. **Junk/background fragments were always force-matched to one of the 9 known classes** — there was no
   "this isn't any known part" option. Fixed with an absolute appearance floor (`min_app_floor`,
   `Config`) independent of the per-class ranking.
4. **The size sub-score was sometimes actively misleading**: its average was *higher* on wrong detections
   than correct ones (0.89 vs 0.86), i.e. a lucky size coincidence could rescue a bad appearance match.
   Fixed by cutting its blend weight (`w_size` 0.3→0.15) and tightening its tolerance — it remains a hard
   *gate* (`min_size_score`) but can no longer dominate the combined score.
5. **The plane fit (table-surface detection) was non-deterministic**: the same identical frame gave 70, 74,
   and 72 detected regions across three back-to-back calls, because `open3d.segment_plane`'s RANSAC was
   unseeded *and* its internal OpenMP reduction is thread-order-dependent (seeding alone did not fix it —
   confirmed by forcing `OMP_NUM_THREADS=1`, which did). **Fixed by replacing it entirely** with a
   deterministic, iteratively-trimmed least-squares plane fit (closed-form SVD, no RANSAC at all) in
   `Detector.height_map`. This is also **~2x faster** (median 18.4 ms vs 38 ms for the plane fit alone) —
   found while chasing the bug, not a separate optimization pass.
6. **A cluttered real scene could produce dozens of candidate regions** (measured: one real frame gave 52,
   of which the 2 real target parts ranked only 4th and 6th by area — the rest was over-segmentation and
   small distractor objects), and every single one was run through DINOv2 regardless. That one frame alone
   cost 779 ms (387 ms of it just the DINOv2 batch). **Fixed with `Config.max_regions_per_frame` (default
   30)**: `Detector.describe` now keeps only the largest-by-area N regions before the expensive
   describe/identify steps. **Verified zero accuracy cost** — re-run on the full held-out set gave
   *exactly* the same accepted/correct counts (277/189, 68.2% precision) as before the cap, while cutting
   the latency tail: p95 217→167 ms, p99 286→189 ms, max 918→636 ms. (Max is still above the 100 ms
   target — the watershed-split cost itself, which happens before the cap applies, is the remaining tail
   contributor on heavily cluttered frames.)
7. **Unbounded scene point clouds fed into ICP** (`pose._points_from_region`) — the root cause of fix #1's
   35.5-second worst-case latency (see below). **Fixed by capping to 1000 points** (fixed-seed
   `np.random.default_rng(0)` subsample — deterministic, same lesson as bug 5). Real measured improvement:
   fix #1's p95 latency 12.7 s → 5.6 s, max 35.5 s → 13.8 s (~2.5x). Still far too slow to use (see the
   fix #1 write-up below for the remaining, unfixed bottleneck in that same, already-disabled path).

## Architecture (SOLID refactor)

`partsid/` is structured so each pipeline stage is an abstract interface with one swappable implementation,
and a thin orchestrator depends only on the interfaces (Dependency Inversion):

```
interfaces.py   Region, Pose6D (data) + ObjectFinder, Describer, Identifier, Decider, PoseEstimator (ABCs)
finders.py      DepthPlaneFinder      -- depth -> candidate Regions (plane removal + watershed split)
describers.py   DinoV2Describer       -- Region -> appearance embedding + geometry (size/xyz/yaw)
identifiers.py  GalleryIdentifier     -- Region -> (class, score, margin) vs a photographed gallery
deciders.py     ThresholdDecider      -- score -> accept/reject + reasons
pose.py         FlatRestPoseEstimator -- geometric 6-DoF pose, no CAD needed, any class (see caveat below)
                ICPPoseEstimator      -- CAD-mesh-refined 6-DoF pose via point-to-plane ICP, real classes only
pipeline.py     PartsDetector         -- Template Method: find -> describe -> identify -> decide -> pose
                build_detector(...)   -- Factory/Builder: the one call an application needs (see below)
core.py         Config, Gallery, Intrinsics, save_frame/load_frame, wilson, calibrate, build_gallery,
                and the original monolithic Detector class
cli.py/camera.py/synth.py   the command-line tool for a REAL RealSense (capture/build/calibrate/run/
                             selftest) -- untested on real hardware, no RealSense was ever connected
```

**Why `core.Detector` still exists and isn't dead code**: `finders.DepthPlaneFinder` and
`describers.DinoV2Describer` are thin wrappers that *reuse* `core.Detector`'s methods via composition
(`Detector.__new__` without `__init__`, or a real instance for the ones needing the torch model), rather
than duplicating the logic into the new files. This was a deliberate risk decision: it gives genuine SOLID
structure (swappable, single-responsibility modules) while guaranteeing the new code behaves *identically*
to the already-tested old code — verified directly (see `verify_pipeline.py`: 0 mismatches between
`core.Detector.verdict()` and `PartsDetector.process()` on real frames, after the determinism fix).

### Portable entry point

```python
from partsid.pipeline import build_detector
det = build_detector("tless_gallery.npz", mesh_dir="bop_tless/models_cad")  # mesh_dir optional
regions = det.process(rgb, depth, K)   # K: partsid.Intrinsics
for r in regions:
    if r.accepted:
        print(r.class_name, r.score, r.xyz_mm, r.pose)   # r.pose is None if no mesh for this class
```

## 6-DoF pose — what's real and what's a stated approximation

- **`FlatRestPoseEstimator`**: needs no CAD model, works for any identified class. Gives true position
  (from depth) and yaw (from the region's principal axis), but the other two rotation axes are *fixed* by
  assuming the part rests on a stable flat face against the table. **This is a real limitation, not a bug**:
  a part balanced on an edge, or mid-fall, gets a confident but wrong answer, because a single depth map
  can't tell the difference. Stated plainly in its docstring.
- **`ICPPoseEstimator`**: uses the real CAD meshes in `bop_tless/models_cad/` (same ones the ground-truth
  poses were built from), registers them against the region's own point cloud via point-to-plane ICP with
  4 yaw restarts (to escape rotational-symmetry local minima), seeded from `FlatRestPoseEstimator`
  (Dependency Inversion: it depends on the `PoseEstimator` interface for its init, not a concrete class).
  Covers genuinely arbitrary orientation.
- **Real-number verification is in progress** (`verify_pipeline.py`, extended to all held-out frames): it
  compares `ICPPoseEstimator`'s output against T-LESS's actual ground-truth poses (`scene_gt.json`,
  `cam_R_m2c`/`cam_t_m2c`, already in the camera frame) and reports rotation error (geodesic angle) and
  translation error (mm) on real matched detections. **With ~3% coverage, a short frame sample often finds
  zero accepted detections to measure** — this was the reason the sample size had to be enlarged to the
  full held-out set. Check `verify3.log` for the latest numbers; if none, that itself is informative (same
  low-coverage problem as detection precision).

## Model size

The only learned component in the whole pipeline is **DINOv2-small, 22.1M parameters** (~85 MB on disk),
used purely for appearance embedding. Everything else — plane fitting, watershed splitting, size/position/
yaw geometry, gallery matching, thresholds, ICP pose fitting — is classical algorithms, not a neural
network. Nothing in this project trains a model; `calibrate()` only searches a 2-parameter (T, M) grid.

## Test data

`bop_tless/` — **BOP T-LESS**, CC-BY-4.0, downloaded from `huggingface.co/datasets/bop-benchmark/tless`.
Real industrial parts (sockets, connectors — not the user's actual 9 parts) photographed with a real
PrimeSense RGB-D sensor (same sensor class as RealSense: structured-light, mm-scale depth). Used because no
real depth camera was available. `test_primesense/<scene>/` has rgb/depth/masks/ground-truth poses;
`models_cad/` has the matching CAD meshes. 9 of T-LESS's ~30 object classes were picked (the best-
represented ones) and relabelled `obj01..obj24` (their original BOP numeric IDs) — **these are not the
user's real parts**, just a stand-in with the same sensor/data characteristics, used to get an honest
signal on the *method* before the user's own camera and parts are available.

Scene-to-split assignment (`tless_io.py: GALLERY_SCENES/CALIB_SCENES/TEST_SCENES`) is hand-picked and
important: each T-LESS scene is one fixed multi-object arrangement filmed from ~50 angles, and which of
the 9 chosen classes appear varies scene to scene — scenes were assigned so every split covers all 9
classes, with **no scene id reused across splits** (no leakage).

## What is NOT done / explicitly unverified

- **Never run on the user's real parts or a real RealSense.** Everything above is evidence about the
  *method*, not a result for the user's actual setup.
- **Precision (68.2%) is far below the 99% target**, and coverage (3.1%) is low — the system mostly
  abstains (safe) rather than guessing wrong, but that's not useful on its own without a working re-capture/
  retry loop feeding back into it (not built).
- **Latency tail (p95 217 ms, max 918 ms) is well over the 100 ms target**; only the median is close.
  Measured on an RTX PRO 6000 workstation GPU, not a Jetson.
- **No Jetson benchmark at all.**
- **ICP 6-DoF pose accuracy numbers**: being measured now (see above); not yet in this file as hard numbers.
- **`cli.py`'s `capture`/`run` commands (real camera path) are untested** — written against the
  `pyrealsense2` API from documentation, never exercised against actual hardware.

## Where things are (on `zeux`, in `~/parts_detector/`)

- `tless_gallery.npz` — the current calibrated gallery (9 classes, thresholds from `calibrate()`).
- `eval_tless.py` / `diagnose_tless.py` / `make_tless_video.py` / `verify_pipeline.py` — the real-data test
  scripts; re-run `eval_tless.py` after any scoring/finder change, it rebuilds gallery+calibration+test
  end to end from real photos.
- `tless_detection_video.mp4` — latest annotated real-data video (accepted detections only).
- `tless_run5.log` — the log behind the "current measured state" table above.
