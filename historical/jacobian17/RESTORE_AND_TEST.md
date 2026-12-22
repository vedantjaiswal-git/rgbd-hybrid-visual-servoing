# Restore and regression instructions

Use a NEW disposable checkout of an authorised copy of the thesis repository. Never apply this patch to the original UR10 checkout, or blindly to the final branch. These are future offline restoration instructions; no robot service or regression experiment was executed while exporting.

## Integrated commissioning variant

Set CHECKOUT to a NEW clone, and SUPPLEMENT to this supplement's root. Obtain the exact parent from an authorised thesis clone; it exists locally in retained origin/phase3-real-robot history, but remote-server availability was not rechecked.

```bash
git -C "$CHECKOUT" checkout --detach 7ae82b5cdb4d95fb8d50c6d7ca3c9d7edddc5cac
git -C "$CHECKOUT" apply --check "$SUPPLEMENT/Jacobian17/4562fc5_scientific_implementation.patch"
git -C "$CHECKOUT" apply "$SUPPLEMENT/Jacobian17/4562fc5_scientific_implementation.patch"
cd "$CHECKOUT"
python3 -B -m unittest phase3_real_robot.hybrid.tests.test_jacobian17_commissioning.CommissioningProfileTests
```

First restore the full parent framework, approved dependencies and replay fixtures described in REPLAY_INPUTS.csv. In the NEW checkout only, relocate saved absolute mask_path references to that checkout's matching fixture; retain original JSON and its checksum separately, and document the relocated working copy. A mask filename pointing to UR10 is not portable. The integrated suite mocks execution boundaries, but still requires saved numerical/image/model inputs, NumPy, OpenCV, PyKDL and framework modules. Do not execute live preflight, runners or the historical document's motion commands. Patch application was verified against exported parent_context, producing all nine expected Git-blob contents; regression suites were not run because the required model is withheld.

## Earlier isolated assessment (different baseline setup)

test_p3_jacobian17_offline is an older unchanged-baseline diagnostic. Do NOT run its full archive replay on the integrated patched tree and interpret its source-identity refusal as a failed scientific result. In a SECOND disposable checkout at 7ae82b5cdb4d95fb8d50c6d7ca3c9d7edddc5cac, copy ONLY source_snapshot/phase3_real_robot/scripts/diagnostics/assess_p3_jacobian17_offline.py and source_snapshot/phase3_real_robot/hybrid/tests/test_p3_jacobian17_offline.py to their matching paths. Leave PRODUCTION_FILES unchanged. That disposable repository's local phase3-real-robot reference must identify 7ae82b5cdb4d95fb8d50c6d7ca3c9d7edddc5cac; arrange that only in the new clone, never by moving the original reference.

After restoring approved fixtures and frozen-source dependencies:

```bash
python3 -B -m unittest phase3_real_robot.hybrid.tests.test_p3_jacobian17_offline.IsolatedAssessmentTests
python3 -B phase3_real_robot/scripts/diagnostics/assess_p3_jacobian17_offline.py --experimental-jacobian-condition-max 17
```

The diagnostic refuses baseline identity/source mismatches, recomputes all sampled guards, and does not authorise physical execution. Missing restricted robot_description.urdf blocks exact archived replay. A substituted model supports new research, not a byte-identical historical replication claim.

Reusing source_snapshot without the historical framework is possible for inspection/porting, not standalone execution. The patch preserves the exact implementation delta; it does not recreate commit 4562fc51018b280e8dd67b6b79a905087178441b and its ancestors. Original Git recovery is the separately withheld verified bundle.
