# Research methodology

Names used consistently: **CAD** = the original method (here: a CAD-inspired 2D baseline, configuration A0);
**CAD-HMM** = CAD with Hidden-Markov-Model temporal occupancy filtering; **T-CAD** = the complete system.

## 1. Research question
Under what sensing and observation conditions can probabilistic multi-vehicle corroboration and HMMs improve the
reliability of Collaborative Anomaly Detection - and when do they bring no benefit or hurt?

## 2. Observation model (A1)
For source i, cell r, observation code z in {U, F, O} at sensor distance d:

    P(z | X = x, d)   estimated from calibration-split counts with add-one smoothing, 5 distance bins (0-50 m)

LLR_i(r) = log P(z | occ, d) - log P(z | free, d), clipped to +-8 nats. Unknown has LLR 0 (uninformative policy;
the `calibrated` policy is available). Missing reports contribute nothing. Four quantities are kept apart: raw
detector confidence (sensor output), calibrated likelihood (this model), posterior occupancy, anomaly score.

## 3. Evidence-weighted CAD score (shared by A1-A4)
For reporter j assessed by ego e, with prior pi (calibrated base rate):

    e_j(r) = clip( (P(not claimed_j(r) | others) - pi_not) / (1 - pi_not), 0, 1 )     evidence against the claim
    w_j(r) = belief of j's own data in its claimed state                              credibility of the claim
    S_j    = A_cell * [ sum_r w_j e_j  +  sum_{r in boxes_j} eFree  +  sum_{r in R_j} eOcc ]   (m^2)

where R_j are corroborated occupied components not covered by j's boxes (remove check). Cells nobody else observes
give e = 0, so priors alone never create anomalies.

| Config | evidence against claim | claim credibility w |
|---|---|---|
| A0 | binary: any other source observes the opposite class (CAD) | 1 |
| A1 | max over other single sources of the calibrated single-observation posterior | calibrated single observation |
| A2 | leave-j-out fused posterior (Section 4) | calibrated single observation |
| A3 | max over other sources of their own HMM-filtered belief (no fusion) | j's own HMM belief |
| A4 | leave-j-out HMM filtered on fused evidence | j's own HMM belief |

## 4. Bayesian leave-one-agent-out corroboration (A2)

    logit P(X_r = occ | Z_{-j}) = logit(pi) + alpha(numberOfR) * sum_{i != j, i observed r} LLR_i(r)
    alpha(n) = 1 / (1 + (n - 1) rho)        (tempered; alpha = 1 is naive independence)

rho is the Pearson correlation of error indicators of two sources observing the same cell, estimated on the
calibration split. Each message carries only the sender's own local map, so no information is counted twice.
Stored per report: per-agent likelihoods, prior, full and leave-one-out posteriors, entropy, corroboration fraction,
number of independent observers.

## 5. CAD-HMM
States X_t in {Free, Occupied}; transition per 0.1 s frame

    T = [[1 - p01, p01], [p10, 1 - p10]]       p01, p10 learned from calibration-split ground-truth cell flips

Forward filter per cell: predicted b^- = b(1 - p10) + (1 - b) p01; emission = product of the per-vehicle calibrated
likelihoods of sources delivering *new* reports (tempered by alpha); posterior b = b^- L1 / (b^- L1 + (1 - b^-) L0);
entropy H(b); temporal surprise -log P(z_t | z_{1:t-1}). No observation -> prediction only (uncertainty grows towards
the stationary distribution; predictions are never treated as evidence). The *excess* surprise of j's claims
(relative to the prior) is an anomaly feature. Offline forward-backward smoothing exists only for analysis.

Motion models: `static` (fixed T), `motionCompensated` (tracked detections of the contributing sources move belief:
vacated footprint -> prior, predicted footprint -> 0.8), `adaptive` (per-cell switch probability grows with the
observed change rate). Emission modes: `perVehicle` (product of likelihoods) or `fused` (one clipped
pseudo-observation of +-3 nats). Temporal evidence counts only where the cell is currently observed
(`evidenceRequiresCurrentObservation`).

## 6. T-CAD decision (A5, A5-LR)
* A5 rule: alert if A0 >= tau_strong (strong CAD alert, never suppressed) OR (A4 >= tau_4 AND not abstaining).
  Abstain ("insufficient evidence") if fewer than 20 of j's observed cells are co-observed by another source.
* A5-LR: standardised L2 logistic regression (C = 1, balanced classes) on log scores, excess surprise, LOO entropy,
  corroboration fraction, #observers, overlap, message age and freshness; trained on the train split; threshold
  chosen on validation; the strong-CAD override and abstention also apply.
A low observation probability indicates *inconsistency*, not malicious intent; outputs are labelled accordingly.

## 7. Ground truth isolation
Models consume `FrameRecord`s (sensor outputs, local perception, messages). Ground truth lives in `FrameTruth`, used by
evaluation, labelling, logging and the UI's GT overlay. Tests check imports, source tokens, record fields and that
corrupted ground truth leaves model outputs unchanged.
