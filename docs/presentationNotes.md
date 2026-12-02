# Presentation notes (CS 528, 15 minutes)

The measured talking points and slide-by-slide narrative are generated from results by
`python scripts/generateReport.py` -> `results/presentation/presentationNarrative.md`.
All presentation artefacts are listed in `results/presentation/presentationManifest.csv` with their provenance and
whether they are *measured*, *illustrative* or *architectural*.

## Live demo checklist
1. Before the talk: `python scripts/generateFigures.py --demos --videos` (records scenarios A-H with seed 42 and renders backup videos).
2. Start: `python scripts/runSimulation.py --scenario C --presentation`.
3. Press SPACE to play. When the first vehicle turns red ("!"), press SPACE to pause.
4. Press 6 (CAD conflicts): red / magenta cells = the inconsistent region. Press 7 (Bayesian posterior), 8 (HMM belief),
   9 (T-CAD evidence). Click the flagged vehicle; the inspector shows A0, corroboration, A4, surprise and the outcome.
5. CTRL+click inside the conflict region: the region inspector shows each vehicle's observation, the Bayesian and HMM
   probabilities and the temporal surprise *at that cell and frame*.
6. Press N to switch to scenario D (transient ghosts) to show how the HMM reacts to one-frame errors; J jumps to alerts.
7. Press G to reveal ground truth (labels are evaluation-only and never used by the models).
8. Fallback if anything fails: play `results/presentation/videos/*.mp4` or replay a recorded run:
   `python scripts/replayExperiment.py --runId demoCContradictory`.

## Wording guidance
* Say "synthetic contradictory report" or "inconsistent report", not "attack", for our injected faults.
* An alert means "inconsistent with independent evidence", not "malicious vehicle".
* Quote the paper's 91.5% / 3% only as the authors' results on their benchmark; our numbers are not comparable.
* Report confidence intervals; say "inconclusive" when the CI includes zero.
