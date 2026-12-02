# Methodology mapping: CAD (paper) -> T-CAD modules

| Paper concept | T-CAD module | Status | Notes |
|---|---|---|---|
| LiDAR sweep | `sensors/lidar.py` | simplified | 2D, 360 rays (1 deg), 50 m, range noise, misses, false returns, ghost blobs. Not a 3D LiDAR. |
| Ground segmentation / free space per 1-degree sector | `perception/occupancy.py::buildOccupancy` | adapted | "ground extent" per ray replaces ground points; free = min(nearest return, ground extent) - margin |
| HD-map background filter | `GridSpec` ROI + `buildOccupancy` | faithful | returns outside the road ROI are background |
| Occupied = convex hulls of clusters | `clusterReturns`, `occupiedHull` | faithful (2D) | hull buffer > half a cell |
| Polygon maps (shared) | `OccupancyObservation.freePolygon/occupiedPolygons`, `V2VMessage` | faithful | polygons travel in messages |
| Polygon -> grid | `rasterizePolygon` (generic, Shapely), `rasterizeFanPolar` (fast, star polygons) | added | unit test checks agreement |
| Ego area | own footprint marked occupied; near-field blind zone Unknown | adapted | blind zone added after diagnosing self-occlusion artefacts |
| Detection boxes | `perception/detections.py` (min-area L-shape fit), `tracking.py` | simplified | 2D geometric detector; optional radar/camera intra-vehicle fusion |
| Temporal / spatial synchronisation (`predictArea`) | `network/synchronization.py::alignReport` | faithful | translate occupied cells by v*dt; swept area -> Unknown |
| Occupancy consistency (sigmaOcc) | `models/cadBaseline.py::CADBaseline.assess` | faithful logic | 8-connected regions >= 1 m^2, 2x2 opening for one-cell slivers |
| Spoof check | `CADBaseline.assess` | adapted | boxes eroded by 0.5 m (2D box-fit tolerance) |
| Remove check | `CADBaseline.assess` | adapted | late-fusion attribution: reporter's own occupied area not covered by its boxes, uncontested by others |
| Threshold choice from ROC | `experiments/ablations.py::fitDecisionLayer` | faithful in spirit | validation split, FPR <= 5% |
| Ego trusted, frame-level alert | `TCADPipeline` + `evaluation/comparisons.frameLevel` | extended | per-reporter attribution + frame-level aggregation |
| Attacks | `simulation/faultInjection.py` | replaced | bounded synthetic contradictory reports (phantom / removal), labelled |
| Evaluation datasets (Adv-OPV2V, MCity) | `simulation/scenarios.py` | replaced | synthetic scenario families A-H + removal |

## Extensions (not in the paper)
| Extension | Module |
|---|---|
| Calibrated observation model P(z \| X, distance) | `models/observationModel.py`, `sensors/calibration.py` |
| Leave-one-agent-out Bayesian corroboration with correlation tempering | `models/bayesianFusion.py` |
| Two-state HMM forward filter, temporal surprise, offline smoother | `models/occupancyHmm.py` |
| CAD-HMM banks (per-source, leave-one-out, full; static / motion-compensated / adaptive) | `models/cadHmm.py` |
| Evidence-weighted CAD scores (A1-A4) | `models/anomalyScoring.py` |
| T-CAD decision layers (rule, logistic), abstention, preserved CAD alert | `models/tcad.py` |
