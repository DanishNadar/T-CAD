# Experimental protocol

## Data generation
* Every scenario is a seeded `ScenarioSpec` (family + seed -> layout, speeds, faults). The PyGame-independent engine
  runs it once at a fixed 0.1 s step for 15 s (150 frames) and records a `Trace`.
* All model configurations (A0-A5-LR) are scored from the same aligned observations inside one pipeline pass; model
  variants (HMM motion model, emission mode, memory gating, naive fusion, uncalibrated likelihoods) are additional
  replays of the identical trace. No configuration ever sees different random sensor data.

## Splits (by scenario, never by frame)
| split | seeds | families | use |
|---|---|---|---|
| calibration | 1000-1001 | normal, occlusion, transientNoise, movingObject, correlatedErrors (no fabrications) | observation model, prior, transitions, rho |
| train | 2000-2002 | all 9 | logistic decision layer |
| validation | 3000-3002 | all 9 | every threshold |
| test | 4000-4004 | all 9 | all reported ablation metrics |
| robustness | 5000-5004 | per experiment | R1-R9 (frozen calibration + thresholds) |
| runtime | 6000 | normal | R10 |
| development | 7001, 7002, 42 | - | debugging only, never reported as results |

## Units of evaluation
* **Report level**: (run, frame, ego, reporter); positive if the report used was generated while a synthetic
  contradictory report was active on the reporter. Benign-fault reports are negatives (the hard negatives).
* **Frame level**: (run, frame, ego); positive if any used report is positive; score = max over reporters.
* **Region level**: claimed cells of a report; tasks "erroneous claim" (claim disagrees with ground truth) and
  "fabricated claim" (cell altered by the synthetic fault); histogram-based AUROC/AUPRC (101 bins).
* **Event level**: contiguous episodes per (ego, reporter, fault id); detection rate and delay (s).
The first 5 frames (filter warm-up) are excluded from report/frame metrics.

## Metrics
TPR, FPR, precision, recall, F1, balanced accuracy, AUROC (Mann-Whitney), AUPRC (average precision), occupancy
accuracy, Brier, NLL, ECE (10 equal-width bins), detection delay, occupancy change latency, per-frame model latency
(mean, p50, p95), filter-state memory.

## Threshold selection (validation only)
A0-A4: smallest threshold with validation FPR <= 5%. Strong-CAD: validation FPR <= 1%. A5 rule tau_4 and A5-LR
probability threshold: smallest value such that (strong-CAD OR (score >= tau AND not abstaining)) has validation
FPR <= 5%. Frozen before any test or robustness evaluation.

## Uncertainty
95% cluster (scenario-run) bootstrap CIs, 2000 resamples for the main tables. Paired comparisons resample the same
runs for both configurations. A difference is called "improves"/"worsens" only if its 95% CI excludes zero; otherwise
"inconclusive". Per-seed win counts are reported. No p-values are claimed.

## Robustness experiments (R1-R10)
| id | manipulated variable | families |
|---|---|---|
| R1 | LiDAR noise scale 0.5-6x | contradictory, removal, transientNoise |
| R2 | packet loss 0-0.8 | same |
| R3 | number of CAVs 2-6 (+ observable/unobservable split) | same |
| R4 | contradictory-report duration 0.1-4 s | contradictory |
| R5 | max traffic speed 4-16 m/s; static vs motion-compensated vs adaptive HMM | movingObject, contradictory |
| R6 | localisation noise sigma 0-0.8 m | same as R1 |
| R7 | independent vs shared disturbance; tempered vs naive fusion | correlatedErrors |
| R8 | network delay 0-0.4 s | same as R1 |
| R9 | HMM transition matrices (4 fixed + learned) | same as R1 |
| R10 | #CAVs, grid resolution, LiDAR rays, #traffic, update period (runtime) | normal |

## Failure accounting
Every run writes `DONE` or `FAILED.json` (with traceback); `results/ablations/runStatus.csv` and
`results/failures.csv` list attempted, successful and failed scenarios. Failed runs are never silently dropped.
