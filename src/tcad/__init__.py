"""T-CAD: Temporal Collaborative Anomaly Detection.

Package layout (strictly separated):
  simulation/   environment, ground truth, motion, scenarios, synthetic faults
  sensors/      synthetic sensor models (environment side: may read world geometry)
  network/      discrete-event V2V message transport
  perception/   vehicle-local processing (NO ground-truth access)
  models/       CAD baseline, observation model, Bayesian fusion, CAD-HMM, T-CAD
  experiments/  trace recording / replay, ablations, robustness
  evaluation/   metrics, calibration quality, statistics (reads ground truth)
  logging/      structured per-vehicle / per-entity exports
  visualization/ PyGame interface and Matplotlib figures
"""

__version__ = "1.0.0"

methodNames = {
    "CAD": "Collaborative Anomaly Detection (CAD-inspired spatial baseline, Zhang et al. 2024)",
    "CAD-HMM": "CAD with Hidden Markov Model temporal occupancy filtering",
    "T-CAD": "Temporal Collaborative Anomaly Detection (full system)",
}
