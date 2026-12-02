# Architecture

```
src/tcad/
  simulation/   engine (fixed step), world + GroundTruth, roads, entities, motion, scenarios (A-H), faultInjection,
                vehicle (agent = entity + own sensors + own LocalPerception), observations (FrameRecord/FrameTruth/Trace)
  sensors/      lidar (2D ray casting), radar, camera (synthetic detector), visibility, noise, calibration
  network/      messages (V2VMessage), communication (discrete-event), latency (delay/loss/clock), synchronization
  perception/   occupancy (GridSpec, polygon maps, polygon->grid adapters), detections, tracking, localPipeline,
                geometry, coordinateFrames                                         <- no ground-truth access
  models/       cadBaseline (A0), observationModel, bayesianFusion, occupancyHmm, cadHmm (filter banks),
                anomalyScoring, tcad (pipeline, A0-A5, DecisionLayer)              <- no ground-truth access
  experiments/  runner (record once / replay many, RunEvaluator), registry, ablations, robustness, sensitivity,
                benchmark, analysis
  evaluation/   classification, calibration, temporal, statistics, comparisons     <- ground truth allowed
  logging/      experimentStore, vehicleLogger (per vehicle/entity/global), eventLogger (snapshots), modelLogger
  visualization/ pygameRenderer (UI), replay (sessions), dashboards, occupancyRenderer, networkRenderer,
                timelines, plotGenerator, exporters
```

## Data flow per frame
1. `SimulationEngine.step()` advances motion, lets each `VehicleAgent` sense (environment side) and perceive (its own
   `LocalPerception`), builds V2V reports, applies synthetic faults, schedules deliveries and returns
   `(FrameRecord, FrameTruth)`.
2. `TCADPipeline.step(FrameRecord)` - for every ego: align the latest report of each sender
   (`alignReport`), run CAD, the observation model, Bayesian LOO fusion, the CAD-HMM banks, the evidence scores and
   the decision layer. Returns per-reporter feature rows (+ grids when visualising).
3. `RunEvaluator.update(output, record, truth)` attaches labels and accumulates metrics.

## Coordinate frames and units
World frame: metres, x east, y north, origin at the intersection centre; yaw counter-clockwise from +x (rad).
Vehicle frame: x forward, y left. Time: simulation seconds, frame k at t = 0.1 k. Grid: 0.5 m cells over the road ROI
(19 836 cells), indexed by flattened ROI index. Areas in m^2, scores A0-A4 in m^2, surprise in nats (x m^2 for sums),
entropy in bits, latency in ms.

## Determinism
Named random streams (`RandomStreams(seed).get(name)`), sorted iteration over agents/receivers/entities, simulation
time only (no wall-clock sleeps), rendering decoupled from the fixed step. Tests in `tests/regression/`.
