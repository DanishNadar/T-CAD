# Implementation report

## Stage summary
| Stage | Delivered | Key files |
|---|---|---|
| 1 Research & architecture | paper (arXiv) + authors' `mvp/defense` code reviewed; mapping of reproducible vs simplified CAD parts | `references/*.md`, `docs/architecture.md` |
| 2 PyGame environment | 4-way intersection, lane paths with turns, car-following + yielding, parked cars/obstacles/buildings, CAV agents with own sensors and perception, 2D LiDAR / radar / camera, protected ground truth | `src/tcad/simulation`, `src/tcad/sensors`, `src/tcad/perception` |
| 3 Network & CAD | discrete-event V2V (delay, jitter, loss incl. bursty, range, re-ordering, clock offsets, update period), synchronisation/motion compensation, CAD occupancy + spoof + remove checks | `src/tcad/network`, `models/cadBaseline.py` |
| 4 Probabilistic models | calibrated observation model, Bayesian LOO fusion with correlation tempering, two-state HMM forward filter + offline smoother, CAD-HMM banks (static / motion-compensated / adaptive, per-vehicle / fused emission), temporal surprise, T-CAD rule + logistic layer with abstention | `src/tcad/models` |
| 5 Experimental pipeline | record-once/replay-many runner, scenario-level splits, frozen thresholds, report/frame/region/event metrics, cluster bootstrap and paired comparisons, resumable parallel batches, failure records | `src/tcad/experiments`, `src/tcad/evaluation` |
| 6 Robustness | R1-R9 condition sweeps + model variants, R10 sequential runtime benchmark | `experiments/robustness.py`, `benchmark.py` |
| 7 Visualisation & exports | 12-view PyGame interface, inspectors, time controls, capture/export/video, deterministic replay; per-vehicle / per-entity / global logs and figures; 20 research figures; presentation manifest | `src/tcad/visualization`, `src/tcad/logging` |
| 8 Documentation & validation | 62 pytest tests (unit, models, simulation, integration, end-to-end, determinism); generated results report | `tests/`, `docs/` |

## Important technical decisions
* **Polygons + grid.** Maps are built and shared as polygons (CAD); inference runs on a 0.5 m ROI grid through an
  explicit adapter. The fast polar adapter for the star-shaped free polygon agrees with exact Shapely rasterisation
  on > 97% of cells for realistic scans (unit test).
* **Per-reporter attribution.** The paper's frame-level alerts are extended to per-reporter scores so a report can
  be corroborated leave-one-out. Frame-level metrics are reported as well.
* **Same observations for all configurations.** A single pipeline pass computes A0-A5-LR from identical aligned
  observations; variants replay the identical trace.
* **Evidence as excess over the prior.** Prevents the low occupancy base rate (1.7%) from turning every occupied
  claim into an anomaly when nobody else observes the cell.
* **No ground truth in inference.** Enforced structurally (separate record types) and by tests.
* **Determinism.** Named random streams; replay of a stored trace reproduces all scores exactly (tested).
* **Diagnosed simulator artefacts** (see `references/researchNotes.md`): self-occlusion blind zone, own-body
  motion compensation, L-shape box fitting, sliver filtering, phantom placement, gating of HMM memory.

## Testing
`pytest -q` runs 62 tests (~2-3 min): geometry/frames, ray casting, occlusion/visibility, observation generation and
determinism, occupancy classification and adapters, network scheduling/loss/ordering, missing observations,
Bayesian posteriors against hand calculations, LOO exclusion, tempering, HMM filter against manual and
forward-backward computations, prediction-only uncertainty growth, temporal surprise, CAD conflicts / sigmaOcc /
spoof check, metrics against scikit-learn, calibration metrics, bootstrap, logging, fault labelling, ground-truth
isolation (static and runtime), replay determinism, ablation job execution with variants, failure recording,
figure generation, headless PyGame rendering, every interactive control of the PyGame app, and an end-to-end workflow test.

## Known issues / not implemented
* The camera and radar are used for intra-vehicle detection fusion only when enabled (`sensors.enabled`); the
  default experiments are LiDAR-only (closest to the paper), so radar/camera effects are not part of the reported
  ablation.
* PyGame live inference runs every configuration for every ego each frame; on large scenes playback can fall
  below real time (simulation time is unaffected).
* Interactive "step back" recomputes from frame 0 (deterministic but takes a few seconds for long runs).
* Model variants are compared with threshold-free metrics only (no per-variant validation thresholds).
* The A5-LR probability is not calibrated (balanced class weights).
