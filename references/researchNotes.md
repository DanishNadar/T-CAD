# Research notes (development log of decisions that affect results)

These notes record design decisions taken *before* final evaluation, with the diagnostic evidence that motivated
them. All diagnostics used development seeds (7001/7002, 42) that are disjoint from the
calibration/train/validation/test/robustness seed ranges.

1. **Baseline noise level of CAD.** The first implementation produced ~60 m^2 of conflict area per *benign* report.
   Diagnosis by categorising conflict cells against ground truth showed (a) motion compensation that painted a
   nominal box at a noisy centre made things worse (55 vs 32 m^2 without compensation), (b) senders' own bodies were
   not motion-compensated, (c) PCA box fits on L-shaped clusters were rotated ~30 degrees, (d) ~66% of remaining
   conflicts were within 1.5 m of a CAV because each CAV's sensor reported free space right up to its own body.
   Fixes: translate observed occupied cells (as the authors' `predictArea`), a `self` detection with odometry
   velocity in each message, min-area-rectangle L-shape fitting, a 1 m near-field blind zone, sigmaOcc region
   filtering plus a 2x2 opening for one-cell slivers, and a 0.5 m spoof-box tolerance. Benign median conflict area
   fell to ~4-6 m^2.
2. **Phantom placement.** An early phantom overlapped a real vehicle (so it was "corroborated" by physics). Phantoms
   are now placed only in road space at least 6 m from any entity at activation.
3. **HMM memory.** Using HMM beliefs of cells a source no longer observes created contradictions from stale memory
   (vehicle trails), giving A3 benign scores > 100 m^2. Temporal evidence now counts only where the source (A3) or
   at least one other source (A4) currently observes the cell. The ungated variant is kept as test variant
   `hmmMemoryEvidence` so its effect is measured, not hidden.
4. **Edge case found by unit tests.** A straight surface exactly on a cell boundary was missed when the hull buffer
   equalled half a cell; the buffer is now strictly larger. A `largeComponents` bug returned the unfiltered mask
   when the morphological opening removed everything; fixed and covered by a test.
5. **Calibration result worth discussing.** The estimated inter-source error correlation is high (rho ~ 0.67):
   errors are concentrated at object boundaries and are shared by vehicles viewing the same object. Tempered fusion
   therefore shrinks agreeing evidence strongly.
6. **Compute budget.** Model variants are replayed only on the test split and compared with threshold-free metrics
   (AUROC, AUPRC, ROC point TPR@FPR=5%), because selecting thresholds per variant would require replaying all
   variants on train/validation as well.
