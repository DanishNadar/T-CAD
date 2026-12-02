# T-CAD: Temporal Collaborative Anomaly Detection for Collaborative Vehicular Perception

CS 528 (Data Security and Privacy) research implementation extending **CAD** - Collaborative Anomaly Detection from
Zhang et al., *On Data Fabrication in Collaborative Vehicular Perception: Attacks and Countermeasures*,
USENIX Security 2024 - with calibrated observation models, Bayesian multi-vehicle corroboration and a Hidden Markov
Model (**CAD-HMM**). The complete system is **T-CAD**.

Everything runs locally on a PyGame-based multi-vehicle simulator: every metric, table and figure is computed from
recorded simulation traces. The reference numbers of the original paper (91.5% detection at ~3% FPR) are the
authors' results on their benchmark and are **not** reproduced or compared one-to-one here.

> Scope: a contained synthetic research environment for defensive consistency validation. Faults are bounded,
> labelled, synthetic edits of V2V report content and benign sensor artefacts. There are no interfaces to real
> vehicles, V2X networks or sensors, and no attack optimisation.

## Install
```bash
pip install -e ".[dev]"          # Python >= 3.10
# optional: pip install -e ".[video]" for GIF export; MP4 export uses ffmpeg if it is on PATH
```
`pygame-ce` is used (API-compatible `import pygame`, wheels for more platforms incl. Windows ARM64). Classic
`pygame` also works where wheels exist.

## Quick start
```bash
python scripts/runSimulation.py                                   # interactive demo, scenario C
python scripts/runSimulation.py --scenario occlusion --seed 42    # any family name or demo letter A-H
python scripts/runHeadless.py --scenario transientNoise --seed 42   # record + per-vehicle/entity exports
python scripts/replayExperiment.py --runId transientNoiseSeed42   # deterministic replay
pytest -q                                                          # 62 tests incl. end-to-end + UI controls
```

## Full reproduction (about 1.5-2 h on a 12-core desktop)
```bash
python scripts/calibrateSensors.py --config configs/sensors.yaml      # calibration split only
python scripts/runAblations.py --config configs/experiments.yaml      # train / validation / test, A0-A5 + variants
python scripts/runRobustness.py --config configs/experiments.yaml     # R1-R9 + R10 runtime
python scripts/evaluateResults.py --input results/experiments/        # recompute tables from saved runs
python scripts/generateFigures.py --input results/experiments/ --demos --videos
python scripts/generateReport.py                                      # docs/resultsReport.md + narrative
```
`make all` runs the same sequence. Every script prints `--help`. Useful options:

| script | options |
|---|---|
| `runSimulation.py` | `--scenario`, `--seed`, `--duration`, `--record`, `--presentation`, `--config` |
| `runHeadless.py` | `--scenario`, `--seed`, `--duration`, `--runId`, `--noFigures`, `--set key=value` |
| `calibrateSensors.py` | `--config`, `--workers`, `--output` |
| `runAblations.py` | `--config`, `--workers`, `--quick`, `--force`, `--skipSimulation`, `--noVariants`, `--recalibrate`, `--bootstrap` |
| `runRobustness.py` | `--config`, `--only R1SensorNoise,...`, `--workers`, `--seeds`, `--skipSimulation`, `--noRuntime`, `--bootstrap` |
| `evaluateResults.py` | `--input`, `--bootstrap`, `--noAblation` |
| `generateFigures.py` | `--input`, `--demos`, `--videos`, `--formats png,svg,pdf`, `--only fig09,...` |
| `replayExperiment.py` | `--runId`, `--exportVideo --start S --end S --view cad`, `--vehicle`, `--fps`, `--verify` |

## Configurations compared
| ID | Configuration |
|---|---|
| A0 | CAD-inspired baseline (occupancy + spoof + remove consistency checks, conflict area) |
| A1 | CAD + calibrated observations |
| A2 | CAD + Bayesian leave-one-agent-out corroboration |
| A3 | CAD + HMM (CAD-HMM) |
| A4 | CAD + Bayesian corroboration + HMM |
| A5 | T-CAD, interpretable rule (strong CAD alert preserved, abstention) |
| A5-LR | T-CAD, logistic-regression decision layer |

All configurations are scored from the *same* recorded observations in one replay pass.

## Headline results (held-out test split: 45 scenarios, 80,081 report-level assessments, 95% scenario-bootstrap CIs)
| | AUROC | TPR @ frozen threshold | FPR |
|---|---|---|---|
| A0 CAD baseline | 0.911 [0.884, 0.933] | 0.521 [0.419, 0.610] | 0.048 |
| A3 CAD-HMM | 0.862 [0.834, 0.888] | 0.325 [0.242, 0.405] | 0.052 |
| A4 CAD + Bayes + HMM | 0.913 [0.882, 0.936] | 0.530 [0.425, 0.624] | 0.048 |
| A5 T-CAD (rule) | 0.909 [0.880, 0.933] | 0.510 [0.408, 0.604] | 0.048 |
| A5-LR T-CAD (logistic) | 0.970 [0.945, 0.986] | 0.896 [0.805, 0.953] | 0.051 |

* CAD-HMM alone and Bayesian corroboration alone are **worse** than CAD (CIs exclude 0).
* Adding the HMM to Bayesian corroboration (A4 vs A2) helps consistently: +0.048 AUROC [0.033, 0.067], and in every
  noise / packet-loss / observer-count condition of the robustness suite; it lowers false alarms on benign-fault
  reports relative to A1/A2 but not below plain CAD.
* The HMM **hurts** for very short contradictions (0.1-0.3 s) and when its memory of unobserved cells is used as
  evidence (AUROC 0.697); its all-source filter partly adopts a persistent phantom, which leave-one-out filtering avoids.
* A4 and the rule-based T-CAD are statistically indistinguishable from CAD; only the learned decision layer improves
  on it, and it may exploit simulator-specific regularities. None of this is comparable to the paper's 91.5% / 3%.

## Results
See **[docs/resultsReport.md](docs/resultsReport.md)** (auto-generated, with 95% scenario-bootstrap CIs and
answers to the 15 research questions, including negative and inconclusive findings), `results/*.csv`, and
`results/figures/`.

## Repository map
```
configs/      YAML configuration (simulation, sensors, network, cad, fusion, hmm, experiments, visualization)
src/tcad/     simulation | sensors | network | perception | models | experiments | evaluation | logging | visualization
scripts/      command-line entry points (above)
tests/        unit, models, simulation, integration (incl. end-to-end), regression (determinism)
data/         calibration/observationModel.json (+ summary)
results/      experiments/<runId>/ (traces, per-vehicle/entity logs), ablations/, robustness/, statistics/, figures/, presentation/
docs/         architecture, simulator guide, methodology, protocol, implementation & results reports, limitations, presentation notes
references/   paper summary, methodology mapping, research notes
```

## Documentation
[architecture](docs/architecture.md) · [simulator guide](docs/simulatorGuide.md) ·
[methodology](docs/researchMethodology.md) · [protocol](docs/experimentalProtocol.md) ·
[implementation report](docs/implementationReport.md) · [results report](docs/resultsReport.md) ·
[limitations](docs/limitations.md) · [presentation notes](docs/presentationNotes.md)
