# Paper summary: Zhang et al. (2024), "On Data Fabrication in Collaborative Vehicular Perception: Attacks and Countermeasures", USENIX Security 2024

Sources consulted for this project:
- arXiv version 2309.12955v2 (HTML). The introduction, threat model (Section 3) and the start of Section 4 were read
  verbatim. Section 5 (CAD) and the evaluation (Section 6) were available to us only through an extracted summary
  of the HTML page; details marked *(summary)* below should be checked against the PDF before being quoted.
- The USENIX PDF exceeded our tool's download size limit and was not read directly.
- Authors' repository `zqzqz/AdvCollaborativePerception` (Apache-2.0): structure and three files of `mvp/defense/`
  (`perception_defender.py`, `detection_util.py`, `sync_handler.py`) were read.

## Problem
Connected and autonomous vehicles (CAVs) share perception data (raw LiDAR, intermediate features or detected
boxes) to see occluded or distant objects. A participant that controls its own vehicle and software can fabricate
the shared data so that a victim's fused perception output contains spoofed objects or misses real ones.

## Threat model (verbatim part, Section 3)
- The attacker physically controls at least one vehicle, with software and hardware privileges, and can alter
  LiDAR point clouds, feature maps or bounding boxes (early / intermediate / late fusion).
- Benign vehicles that the attacker does not control exist.
- Physical sensor attacks (LiDAR/GPS spoofing) and breaking cryptography are out of scope: messages are authenticated
  but their *content* can be false.
- Attacks must respect sensor physics, be targeted, and be computed in real time using only earlier frames
  ("zero-delay" scheduling within one 100 ms LiDAR cycle).

## Attacks (for context only - not implemented in this project)
Black-box ray casting (spoofing by inserting points consistent with occlusion, removal via an offline
"adversarial shape") for early fusion and online white-box perturbation for intermediate fusion; late-fusion
box manipulation. Reported success above 86% on simulated scenarios. **T-CAD does not implement any of these**;
it replaces them with bounded, labelled, message-level synthetic contradictions.

## Collaborative Anomaly Detection (CAD) *(summary)*
1. Each CAV builds a 2D occupancy map per LiDAR frame with classes **free / occupied / unknown**, as polygons
   (reported size about 10 KB, 300-1000 vertices), plus motion metadata for on-road objects.
2. Point segmentation: background removal with an HD map, RANSAC ground removal, density clustering of objects.
3. Space segmentation: occupied = convex hulls of object clusters; free = space bounded by ground points per
   1-degree sector up to the nearest non-ground point; unknown = everything else (occlusions, > 50 m).
4. Maps are shared over V2V and transformed to a common frame; remote occupied regions are motion-compensated to
   the ego time using tracking.
5. **Occupancy consistency**: regions classified occupied by one vehicle and free by another; conflicts smaller than
   an area threshold sigmaOcc are ignored; the ego's own map is trusted.
6. **Perception-occupancy consistency**: a predicted box overlapping merged free space (spoof) or a merged occupied
   region not covered by any predicted box (removal), each with an area threshold.
7. Thresholds are chosen from ROC curves (no single numeric value was found in the summary).

## Reported results (authors' numbers, *not ours*)
- Abstract: CAD "detects 91.5% of attacks with a false positive rate of 3% in simulated scenarios"; the
  introduction states FPR < 3% on Adv-OPV2V and Adv-MCity.
- *(summary)* Per-attack TPR/FPR between 38% (ray-casting removal) and 85% (late-fusion spoofing) with FPR 2-6%;
  real-world Adv-MCity TPR 85.3%, FPR 2.6%; synchronisation raises TPR substantially; ~15 ms for consistency
  checks and ~92 ms end-to-end.
- *(summary)* Limitations: needs at least one benign vehicle observing the attacked region; detects but does not
  resolve anomalies; weaker for pedestrians/cyclists.

## What the authors' code shows (read directly)
- `perception_defender.py`: remove check = occupied area minus predicted-box areas; spoof check = box area
  intersected with free areas; merged free area = union of each vehicle's free area minus its ego area; lane-area
  filter requires > 95% overlap.
- `detection_util.py`: segments rejected beyond 50 m, with max pairwise extent > 8 m, or area outside [0.5, 20] m^2.
- `sync_handler.py`: constant-acceleration prediction of tracked objects (10 Hz), occupied polygons translated by
  the predicted displacement and subtracted from free space.
