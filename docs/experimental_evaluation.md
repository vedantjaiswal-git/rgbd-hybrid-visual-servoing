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
