# Experimental evaluation and evidence

The thesis/deck define the scientific narrative. The source inventory records original/candidate identities and transformations. No synthetic image or invented intermediate control trace is experimental evidence.

## Phase 1

The final endpoint population has 794 rows. Cube A6–A8 terminal statistics use 48 positioning-initiated cases; other groups use 50. The older provisional 798-row policy is not used. A3 measures handoff, not completed alignment. Corner convergence, persistent moment convergence, strict geometric completion and manual operational alignment are distinct quantities.

The approved reporting population explicitly includes cube A2 samples 0041 and 0048 at their last valid observation before a final applied update whose subsequent capture failed. Their original `available=False` flag and missing-reason qualifier are retained; the reproduction does not relabel them as observed post-update endpoints. This yields the reported A2 n=50. A4 also retains its different reference margin (20 px versus the usual 10 px), another reason these are not strictly interchangeable protocols.

A8 mean centroid errors are 3.50/4.65 px for cube/cuboid, area errors 1.17/1.36%, and orientation errors 0.25/0.37°. Different budgets and initialisation mean these comparisons are not equal-budget causal ablations.

## Phase 2

Common endpoint errors use the existing 100-row common-raster measurement set,
not the mixed contour/raster area column of the original numerical ledger. This
reproduces the thesis Table 5.2 / defence slide 29 overall means: 7.26 px centroid,
8.24% area and 2.28 deg orientation. See [results and metric semantics](../results/summary.md).

Across 100 cases: 90 strict A6 completions, 10 A8 admissions, two native local convergences and one additional terminal acceptance yield 93 numerical acceptances. Written adjudication separately reports 97 operationally aligned endpoints. Included raw-derived operational fields are not a new complete per-case manual label set; the aggregate remains a separate evidence item.

Ten geometric non-completions comprise five iteration limits, two unavailable-safe-recovery and three bounded-progress stops. Seven A8 continuations lack numerical acceptance: six weighted-error-increase stops and one centroid oscillation. Four are nevertheless assessed operationally aligned. One centroid-hold relaxation diagnostic achieved completion outside the frozen study; reported frozen outcomes were not changed.

## Physical evidence

The nine selected records retain full-precision endpoint measurements, geometry, action counts, depth strategy, machine classification and operator/video qualifiers. Their means are 3.84 px, 4.07% and 0.73°. This selected population demonstrates feasibility, not an unbiased success probability. Genuine home/pre-grasp/lift photographs cover all three objects. Original B1 curves/observations, depth support, workspace reconstruction and segmentation-recovery figures document actual behaviour and failure adaptations.

## Reproduction scope

The offline script recalculates endpoint statistics and numerical routing counts from preserved CSVs. It does not rerun Isaac, reconstruct every endpoint from raw masks, repeat manual adjudication, run model-dependent Jacobian17 regression or operate hardware. Those require separately documented data and platform prerequisites.

Sources: thesis Tables 5.1–5.5 and Appendix A; final endpoint, 100-case and nine-run source records.

## Simulation architectures and evaluation protocols

The Isaac 5.1 workcell comprises a UR10, eye-in-hand RGB-D camera, parallel-jaw
gripper, pedestal, workbench and cuboidal targets. The fixed geometries are a
100 × 100 × 100 mm cube and 120 × 50 × 40 mm rectangular cuboid. Each fixed-object
dataset contains 50 task configurations. Common features, analytical goals,
geometric candidates and supervisors are retained in the organised source package.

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

[Simulation navigation](architecture.md) links the benchmark wrappers,
perception, A6 supervisors and Phase 2 runner. Historical scripts can initialise
Isaac at startup and expect non-bundled scene/data paths. The frozen simulation
camera-motion conversion and square-edge derivative approximations remain
visible; replacing them retrospectively would change the evaluated method.

Preserved-table analysis, full raw replay and fresh simulator execution are
different reproduction levels. Fresh execution requires legitimate scene/model
assets, prim paths, GPU/renderer, mounting/intrinsic configuration and compatible
Isaac 5.1/Python 3.11. The installed-state record is not a lockfile for every
historical campaign. No fresh simulation is claimed in local portfolio validation.

## Physical UR10 implementation

The physical system combines an eye-in-hand Azure Kinect DK, measured UR10 joints, ROS1 interfaces, PyKDL kinematics, bounded trajectories and Robotiq contact/grasp sequencing. It is a substantive implementation and experimental component.

Finite camera targets map through mounting transforms into IK; differential corrections map into bounded joint increments. Feedback freshness, association, settling and trajectory completion qualify policy advancement. Application checks do not replace commissioned robot safety infrastructure. The authored URDF/PyKDL adapter is retained; institute models and installed driver/controller/launch sources are not.

## Sensing adaptations

Blue-object shadow/background contamination motivated validation and same-capture alternative-region recovery. Green/red measured filtered-top coverage was 52.08% versus 9.80% in the documented comparison; these denominators differ from displayed RGB contours. The red variant infers a top plane using measured table support and known 40 mm height. Inferred geometry is not measured object depth. It requires observable planar support and geometric consistency.

## Positioning to grasp

Physical precision uses 5 px centroid, 5% relative raster-area and 5° symmetry-aware orientation error, plus validity checks. It does not require simulation's five-observation native convergence. Accepted positioning precedes fresh surface geometry, near-vertical fixed-orientation descent, closure/contact checks and reverse-path lift. The contact segment has no continuously correcting visual feedback.

Selected records cover blue 80×80×40 mm, green 120×50×40 mm and red 150×50×40 mm objects, three executions each. Mean terminal errors are 3.84 px, 4.07% and 0.73°. Operator/video confirmation remains separate from machine classifications. Joint logs do not independently measure metric object lift. Historical blue records do not establish every later software bound. HEAD source is not proof that all nine runs used byte-identical software; archived run-specific snapshots take precedence for historical details.

Hardware reproduction requires authorised models/equipment, valid calibration, SDKs, drivers/controllers, operator authority and independent commissioning. Offline release tools do not construct hardware interfaces.

## Comparisons and diagnostics

A1-A8 compare feature representations, initialisation and receding positioning under different recorded protocols. They are not an equal-budget causal ablation. The corrected derivative and centroid-hold diagnostic did not change the frozen results. Use final endpoint evidence and the original distribution figure. Jacobian17 is a separate historical experiment.
