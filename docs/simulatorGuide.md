# Simulator guide

## Running
```bash
python scripts/runSimulation.py                       # scenario C, seed 42, live inference
python scripts/runSimulation.py --scenario B --seed 7 --record
python scripts/runSimulation.py --presentation        # larger fonts, reduced labels
python scripts/replayExperiment.py --runId demoCContradictory
```
On first start without calibration/thresholds the UI falls back to the nominal observation model and default
thresholds (shown in the header as `obs: nominal`, `thr: default`). Run `scripts/runAblations.py` first for the
calibrated model and validation-selected thresholds.

## Scenarios
| key | family | what to look at |
|---|---|---|
| A | normal | consistent collaboration; benign noise only |
| B | occlusion | `trf00` hidden from `cav00` by the NE building, visible to `cav01` (entity inspector: click it) |
| C | contradictory | one CAV's reports contain a synthetic phantom vehicle for 2.5-5 s |
| D | transientNoise | 1-3 frame ghost returns: compare A0 vs A3/A4 reactions |
| E | movingObject | dense crossing traffic: HMM change latency |
| F | missingObservations | bursty packet loss + a contradictory report |
| G | correlatedErrors | shared spray/dust disturbance seen by several CAVs |
| H | persistentFabrication | contradiction sustained until the end |
| - | removal | report claims a real object's footprint is free |

## Views (keys)
1 world, 2 vehicle perception (selected CAV's own map), 3 LiDAR rays/points (all CAVs), 4 sensor fusion (FOV cones,
radar/camera detections), 5 merged occupancy (CAD merge; red = contested), 6 CAD conflicts (red occupancy, magenta
spoof, cyan remove), 7 Bayesian posterior (purple; yellow = uncertain 0.25-0.75), 8 CAD-HMM filtered belief,
9 T-CAD (A4 cell evidence; flagged reporters outlined red with "!", abstentions yellow), 0 ground-truth comparison
(green TP, red FP, yellow FN), - communication network (arrows = deliveries this frame), = evaluation diagnostics.

## Controls
SPACE play/pause, RIGHT one frame (= one 10 Hz sensor update), SHIFT+RIGHT next V2V update, LEFT step back
(deterministic recomputation), UP/DOWN speed, R reset, N/B next/previous scenario, J/K next/previous T-CAD alert,
TAB next vehicle, click = vehicle inspector, click non-CAV (or SHIFT+click) = entity inspector, CTRL+click = region
inspector, wheel zoom, right-drag pan, Z reset view, L/G/C/F/D layers, P presentation mode, S screenshot,
E export diagnostic JSON, V record frames (MP4/GIF on stop), W write trace, H help, Q quit.
Outputs: `results/replays/<runId>/{captures,exports,videoFrames*}`.

Playback: the simulation advances in whole 0.1 s frames at `simulationStepsPerSecond x speed`; rendering rate does not
change results. Model inference runs live, so playback can be slower than real time on large scenes.

## Output files of a headless run (`scripts/runHeadless.py`)
`results/experiments/<runId>/`
* `trace.pkl.gz` full recorded trace; `experimentConfig.yaml`; `runMetadata.json`; `summary.json`; `modelArtifacts.json`
* `vehicles/<cav>/`: `sensorObservations.csv` (returns, detections, mean raw confidence, F/O/U cell counts, GT ghost/miss
  counts), `detections.csv` (m, rad, m/s), `occupancy.csv` (cells; x 0.25 m^2), `messages.csv` (network events, s),
  `cadScores.csv` (m^2), `bayesianBeliefs.csv`, `hmmStates.csv`, `hmmRegionDiagnostics.csv` (previous, predicted,
  log-likelihoods, posterior, entropy (bit), surprise (nats), transitions, observations, GT), `tcadScores.csv`,
  `trajectory.csv` (true vs estimated pose), `events.jsonl`, `figures/*.png`
* `entities/<id>/`: `observations.csv`, `visibility.csv`, `estimates.csv`, `consistency.csv`, `figures/`
* `global/`: `groundTruth.csv`, `eventLog.jsonl`, `networkLog.csv`, `fusedOccupancy.csv`, `anomalyEvents.csv`,
  `reportRows.csv`, `snapshots/*.png|json` (evidence summaries generated from logged values)
Every row has runId, scenarioId, time (s), frame and agent/entity/region ids; `configId` is the hash of the merged config.
Columns prefixed `groundTruth` or named `label`/`observable`/`visibleFraction` are evaluation-only ground truth.
