# Limitations

1. **Simplified sensing.** The LiDAR is a single horizontal plane with one return per ray, analytic noise and no
   intensity, ground model or beam divergence. Radar and camera are synthetic detection models (no RF propagation,
   no images, no learned vision). Absolute TPR/FPR values are properties of this simulator, not of real sensors.
2. **Synthetic threat model.** Contradictory reports are bounded, labelled message edits (phantom vehicle with a
   consistent shadow; removal of a real object's footprint). They are not optimised, not adaptive, and do not model
   the ray-casting / adversarial attacks of Zhang et al. An adaptive adversary aware of T-CAD's temporal model could
   behave differently (e.g. slowly growing fabrications).
3. **Ground-truth-dependent design choices.** Some engineering choices (blind zone, sliver opening, spoof margin,
   evidence gating) were made after diagnosing development scenarios. Development seeds were disjoint from all
   reported splits, but the choices still reflect this particular simulator.
4. **Independence and correlation.** Tempered fusion uses one global exchangeable correlation rho estimated on the
   calibration split. Real error correlations are spatially varying and condition dependent; R7 probes only one
   disturbance model.
5. **Missing observers.** Every CAD-style method needs at least one other vehicle observing the region. Contradictions
   in regions nobody else sees are essentially undetectable; T-CAD abstains rather than resolving them.
6. **Calibration shift.** Likelihoods and transitions are calibrated at default noise, density and network settings;
   robustness conditions deliberately keep them frozen, so part of the measured degradation is calibration mismatch.
7. **Scenario realism.** One four-way intersection, simple kinematics with car-following and yielding, vehicles only
   (no pedestrians), 15 s scenarios. Results may not transfer to other layouts or traffic.
8. **Statistics.** Test set sizes are tens of scenarios; CIs are scenario-bootstrap CIs, so small effects are often
   inconclusive. Rows within a scenario are correlated; we never treat them as independent.
9. **Runtime.** Latencies are from a single-threaded Python/NumPy prototype on a desktop computer, model inference
   only. They say nothing about end-to-end automotive latency or embedded hardware.
10. **Learned decision layer.** A5-LR may exploit regularities of this simulator (e.g. message age patterns); its
    probability output is not claimed to be calibrated (class-balanced training).
11. **Untested abstention, rare unobservable fabrications.** In the test split the abstention rule (< 20 co-observed
    cells) never triggered and only 12 of 3,560 positive reports concerned a region no other vehicle observed, so the
    "no corroborating observer" case is supported mainly by R3 (2-CAV runs), not by the main ablation.
12. **CAD components.** On our data the occupancy-conflict component of CAD alone ranks reports better (AUROC 0.932)
    than the full A0 score (0.911); the spoof/remove checks add noise with our 2D detector. We kept the paper's
    structure for A0 rather than tuning the baseline on test data.
13. **No real-world deployment claim.** No real V2X stack, vehicles or sensor data were used.
