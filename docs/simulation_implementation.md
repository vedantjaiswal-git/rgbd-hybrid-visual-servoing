# Simulation architectures and evaluation protocols

The Isaac 5.1 workcell comprises a UR10, eye-in-hand RGB-D camera, parallel-jaw
gripper, pedestal, workbench and cuboidal targets. The fixed geometries are a
100 × 100 × 100 mm cube and 120 × 50 × 40 mm rectangular cuboid. Each fixed-object
dataset contains 50 task configurations. Common features, analytical goals,
geometric candidates and supervisors are retained in the original namespaces.

## A1–A8 comparison

| ID | Initialisation and controller | Cube maximum | Cuboid maximum |
| --- | --- | --- | --- |
| A1 | Direct fitted-corner IBVS from raw start | 160 corner iterations | 160 corner iterations |
| A2 | Direct moment IBVS from raw start | 300 updates / 301 observations | 300 updates / 301 observations |
| A3 | One-shot geometric initialisation; achieved handoff | Candidate sweep | Candidate sweep |
| A4 | Independent corner refinement from A3 | 60 iterations | 60 iterations |
| A5 | Independent moment refinement from A3 | 300 updates / 301 observations | 150 updates / 151 observations |
| A6 | Receding geometric positioning | 100 coarse actions | 100 coarse actions |
| A7 | Independent corner refinement from documented A6 endpoint | 60 iterations | 60 iterations |
| A8 | Independent moment refinement from documented A6 endpoint | 300 updates / 301 observations | 150 updates / 151 observations |

Budgets are maxima, not equal observed effort. A4/A5 and A7/A8 are independent
comparisons. Cube A6–A8 statistics cover 48 positioning-initiated cases; other
groups use 50. A4 retains a different 20 px reference margin versus the usual
10 px, and A3 reports a handoff rather than completed positioning. These are
not equal-budget causal ablations. Source: thesis Sections 4.2–4.4 and Appendix
Table A.2; defence B06.

## Distinct acceptance definitions

| Criterion | Definition |
| --- | --- |
| Strict geometric completion | 10 px centroid, 10% absolute relative area, 5 deg symmetry-aware orientation; geometric contour/reference raster metric |
| Native corner convergence | Normalised fitted-corner RMSE ≤ 0.015 |
| Native moment convergence | Absolute normalised centroid components ≤ 0.005; scale error ≤ 0.025; active angular error ≤ 1 deg; scaled feature-error norm ≤ 0.030; five consecutive observations |
| Terminal A8 acceptance | Same moment thresholds at the terminal observation, without the five-observation persistence requirement |
| Simulation operational alignment | Separately recorded task-aware manual assessment |
| Physical precision | 5 px centroid, 5% raster-to-raster area, 5 deg orientation plus validity checks; no simulation persistence rule |

## Frozen Phase 2 policy

Phase 2 adds 100 configurations across eight previously unevaluated dimensions
within the cube/cuboid families. Strict A6 completion ends positioning. Otherwise,
eligible geometric non-completion can admit A8, using the same family-specific
budgets above. The analytical goal changes with known geometry; controller tuning
and routing remain frozen. Of 100 cases, 90 complete A6 and 10 admit A8; the full
policy yields 93 numerical acceptances and 97 separately assessed operational
alignments. See [results](../results/summary.md).

## Implementation and reproduction

[Simulation navigation](../simulation/README.md) links the benchmark wrappers,
perception, A6 supervisors and Phase 2 runner. Historical scripts can initialise
Isaac at startup and expect non-bundled scene/data paths. The frozen simulation
camera-motion conversion and square-edge derivative approximations remain
visible; replacing them retrospectively would change the evaluated method.

Preserved-table analysis, full raw replay and fresh simulator execution are
different reproduction levels. Fresh execution requires legitimate scene/model
assets, prim paths, GPU/renderer, mounting/intrinsic configuration and compatible
Isaac 5.1/Python 3.11. The installed-state record is not a lockfile for every
historical campaign. No fresh simulation is claimed in local portfolio validation.
