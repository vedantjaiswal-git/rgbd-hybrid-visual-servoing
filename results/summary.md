# Results at a glance

Measurements and figures follow the submitted thesis (2 December 2026) and defence
(14 December 2026). Recalculate the tables with `python scripts/reproduce_results.py`.
The checked-in records retain their original precision; displayed values are rounded.

## Phase 1: controller comparison

Each metric is **mean / median**. Area is absolute relative raster-to-raster area error;
orientation uses C4 equivalence for cubes and C2 for rectangular cuboids.

| Geometry | Architecture | N | Centroid (px) | Area (%) | Orientation (deg) |
| --- | --- | --- | --- | --- | --- |
| cube | A1 | 50 | 32.43 / 8.97 | 10.33 / 4.01 | 1.58 / 0.00 |
| cube | A2 | 50 | 22.64 / 2.95 | 5.03 / 1.18 | 0.91 / 0.00 |
| cube | A3 | 50 | 81.74 / 76.61 | 30.18 / 30.30 | 20.44 / 19.37 |
| cube | A4 | 50 | 21.31 / 11.53 | 8.80 / 2.58 | 4.51 / 0.80 |
| cube | A5 | 50 | 33.12 / 4.21 | 7.23 / 0.69 | 8.36 / 0.00 |
| cube | A6 | 48 | 6.40 / 6.17 | 9.30 / 8.60 | 2.51 / 1.94 |
| cube | A7 | 48 | 6.37 / 6.04 | 5.65 / 5.91 | 1.21 / 1.31 |
| cube | A8 | 48 | 3.50 / 2.61 | 1.17 / 1.29 | 0.25 / 0.00 |
| cuboid | A1 | 50 | 34.63 / 8.44 | 13.18 / 4.58 | 5.24 / 0.72 |
| cuboid | A2 | 50 | 32.03 / 4.60 | 3.16 / 1.48 | 0.61 / 0.16 |
| cuboid | A3 | 50 | 175.92 / 178.30 | 21.25 / 19.40 | 22.30 / 19.52 |
| cuboid | A4 | 50 | 23.80 / 8.26 | 3.70 / 1.83 | 4.56 / 1.40 |
| cuboid | A5 | 50 | 20.00 / 5.46 | 1.57 / 0.90 | 1.31 / 0.48 |
| cuboid | A6 | 50 | 6.42 / 6.01 | 8.86 / 8.15 | 2.67 / 3.65 |
| cuboid | A7 | 50 | 6.22 / 5.73 | 6.43 / 6.12 | 1.53 / 1.42 |
| cuboid | A8 | 50 | 4.65 / 3.04 | 1.36 / 1.22 | 0.37 / 0.27 |

Source: submitted Table 5.1; all 96 means/medians agree to its reported precision.
Cube A6–A8 use 48 positioning-initiated cases. Cube A2 includes two last-valid
observations before failed terminal captures; these are explicitly flagged in the CSV.
A3 is an achieved initialisation handoff. Different budgets, reference margins and
criteria mean these are descriptive comparisons rather than equal-budget ablations.

![Original Phase 1 error distributions](figures/phase1_terminal_errors.png)

The accompanying [outcome figure](figures/phase1_outcomes.png) distinguishes native
convergence from operational alignment. A7 and A8 are independent refinements from
the documented A6 endpoints; they are not sequential A7→A8 stages.

## Phase 2: frozen generalisation policy

The 100 cases cover 50 cubes and 50 rectangular cuboids. Geometry-conditioned
reference generation changes with known dimensions; controller tuning remains frozen.
There are 90 strict A6 completions and 10 A8 admissions. Two native local convergences
plus one terminal-threshold acceptance give **93 numerical acceptances**. Written
adjudication separately records **97 operational alignments**.

| Geometry (mm) | N | A6 strict | A8 admissions | Numerical | Reported operational |
| --- | --- | --- | --- | --- | --- |
| cube 75 × 75 × 75 | 13 | 8 | 5 | 9 | 13 |
| cube 87.5 × 87.5 × 87.5 | 13 | 12 | 1 | 13 | 13 |
| cube 112.5 × 112.5 × 112.5 | 12 | 10 | 2 | 11 | 11 |
| cube 125 × 125 × 125 | 12 | 12 | 0 | 12 | 12 |
| cuboid 150 × 50 × 40 | 13 | 13 | 0 | 13 | 13 |
| cuboid 90 × 50 × 40 | 13 | 13 | 0 | 13 | 13 |
| cuboid 150 × 70 × 40 | 12 | 11 | 1 | 11 | 11 |
| cuboid 100 × 40 × 40 | 12 | 11 | 1 | 11 | 11 |

Source: submitted Table 5.3 and defence B07. Operational cells are transcribed
aggregate assessments, not manufactured per-case labels. All numerical geometry
counts independently reproduce from the retained case ledger.

### Common endpoint errors across all 100 cases

| Population | N | Centroid mean / median (px) | Area mean / median (%) | Orientation mean / median (deg) |
| --- | --- | --- | --- | --- |
| all | 100 | 7.26 / 5.84 | 8.24 / 8.01 | 2.28 / 1.66 |
| cube | 50 | 5.64 / 4.90 | 7.10 / 7.97 | 1.53 / 1.38 |
| cuboid | 50 | 8.87 / 6.23 | 9.38 / 8.13 | 3.02 / 1.85 |

These values include non-accepted configurations and agree with submitted Table 5.2
and defence slide 29. They use the existing common-raster endpoint measurements in
[phase2_common_raster_endpoints.csv](simulation/phase2_common_raster_endpoints.csv).
The original numerical ledger retains **mixed area semantics**: 90 geometric endpoints
use contour-to-raster area, while 10 analytical endpoints use raster-mask area. Its
`final_area_semantics` column preserves that distinction. Averaging its raw area column
would give 9.02%, which is not the common-raster 8.24% reported here. No original
measurement or frozen success classification has been overwritten.

The ten geometric non-completions comprise five iteration-limit, two unavailable-safe-
recovery and three bounded-progress stops. Seven A8 continuations lack numerical
acceptance: six weighted-error-increase stops and one centroid oscillation. Four of
those seven were assessed operationally aligned. One additional terminal acceptance
also has a weighted-error stop label; acceptance and stop labels are different fields.
The separate centroid-hold relaxation diagnostic did not change the frozen outcomes.

## Physical UR10 positioning and grasping

Nine selected successful executions span three geometries (three runs each). The
recorded final errors all satisfy 5 px centroid, 5% area and 5 deg symmetry-aware
orientation limits, together with the active protocol checks.

| Record | Object | Centroid (px) | Area (%) | Orientation (deg) | A6 targets | A8 targets |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | blue | 4.354 | 4.058 | 0.000 | 15 | 18 |
| B1 | blue | 4.599 | 3.351 | 0.000 | 13 | 21 |
| B2 | blue | 3.932 | 4.662 | 0.000 | 7 | 28 |
| G1 | green | 4.198 | 3.301 | 0.136 | 27 | 13 |
| G2 | green | 4.538 | 3.786 | 0.681 | 7 | 27 |
| G3 | green | 3.844 | 4.822 | 1.262 | 27 | 17 |
| R1 | red | 3.286 | 4.364 | 3.519 | 31 | 4 |
| R2 | red | 4.469 | 3.693 | 0.691 | 22 | 18 |
| R3 | red | 1.327 | 4.620 | 0.292 | 6 | 28 |

**Overall means: 3.84 px centroid, 4.07% area and 0.73 deg orientation.**
Source: submitted Table 5.4 and defence B10. Photographs show representative
[home / pre-grasp / lift progressions](../media/README.md). Positioning is visually
closed-loop; the subsequent descent and lift are separately planned and monitored.
The selected population demonstrates feasibility and does not estimate a physical
success probability. Operator/video confirmation and machine classifications remain
separate; independent metric object-lift measurement is not claimed.

![B1 recorded positioning-error trajectories](figures/B1_error_trajectories.png)

The physical sensing work also includes [measured-depth support](figures/measured_depth_support.png),
[tabletop reconstruction](figures/workspace_reconstruction.png) and
[same-capture segmentation recovery](figures/segmentation_recovery.png). These are
documented adaptations, not extra success-rate trials.

Read [evaluation definitions](../docs/experimental_evaluation.md),
[limitations](../docs/limitations_and_future_work.md) and the
[figure catalogue](figures/README.md) for scope and attribution.
