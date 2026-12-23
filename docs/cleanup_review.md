# Pre-merge cleanup review

This is a historical pre-merge audit, not a pending cleanup proposal. The
**220-file cleanup was merged into `main` on 23 December 2026**, in commit
`dd4ee038255ae74783a7f98fd11da59c9290d337` (pull request #1). The cleanup branch
was subsequently deleted. Post-merge GitHub Actions passed on Python 3.10 and
3.12, with 31 tests passing on each interpreter. The findings below retain their
pre-merge context; the v1.0.0 release is recorded in the [changelog](../CHANGELOG.md).

## Scope and baseline

Historical review branch: `cleanup/thesis-portfolio-20261223`. Recoverable pre-cleanup baseline:
`8c9ed42e96e9c299abf700d5752ef460441bea18`. At this review stage, no commit, merge, push, tag or release had been made.
The proposed working tree contained 220 files; the 254-file baseline and index
were preserved. The merge recorded above completed this proposal.
The original thesis repository and private archive were not modified.

All 254 baseline files were read: 218 text files, including 138 parsed Python
files, plus decoded images, extracted figure PDFs and loaded depth arrays. Each
has one disposition in [cleanup_disposition.csv](../provenance/cleanup_disposition.csv),
with content, methodological role, dependencies/references, evidence flag,
reason, public baseline hash and available original archive identity. Dependency
references are a conservative textual/AST inventory; literal filenames can match
historical copies or metadata as well as active imports. Removal decisions also
use actual import relationships and the final frozen source table.

| Decision | Baseline files |
| --- | ---: |
| Keep | 74 |
| Move | 95 |
| Rename (may also move) | 44 |
| Merge | 14 |
| Remove | 27 |

The new [implementation map](architecture.md) distinguishes final code, reused
helpers and platform entry points. Navigation-only directories and repeated setup
guides are consolidated. The four unused six-DOF modules form an isolated variant
family. Jacobian17 is a non-final, isolated snapshot containing no original
measurements; it remains recoverable from main. Its optional model-dependent
tests are not conflated with the final controller or portable suite.

## Scientific preservation

- All 43 evidence files retain their baseline bytes: CSV/JSON measurements,
  original figures and previews, photographs, registered RGB-D arrays/images.
- All 115 retained research Python ASTs match the baseline after only the
  explicit source-path, import, module-name and repository-root relocations in
  [cleanup_relocations.json](../provenance/cleanup_relocations.json).
- Numeric fields and structure in all 16 retained robot configuration JSONs
  are unchanged. The source manifest has current derivative hashes and separate
  pre-cleanup source hashes; archive-original hashes are never overwritten.
- Scientific experiment IDs, data paths, result labels and protocol variants
  remain meaningful. No gains, safety limits, trajectories or equations change.
- MIT and the complete Robotiq BSD notice are byte-identical. The content licence
  changes only its documentation link. Both Robotiq components and the borrowed
  activation procedure remain attributed; unavailable installed-source identity
  and absence of redistribution rights over that package remain explicit.

`python scripts/verify_cleanup.py --baseline` reads original blobs from main and
checks the permitted mechanical transformation, without importing hardware or
simulator runners. The portable form checks the reviewed AST fingerprints,
evidence bytes, file dispositions and four-column approval register in CI.

## Validation on 23 December 2026

The original local validation was run from the actual D: repository using
Python 3.12.14 and NumPy 2.3.5. Those pre-merge findings are preserved below;
the CI row records the subsequent successful hosted runs.

| Check | Result |
| --- | --- |
| Portable unit suite | 30 passed, one skipped: OpenCV unavailable; includes the A3/A4/A5 path regression |
| Phase 1 reproduction | 794 endpoints; all 96 reported statistics agree at thesis precision |
| Phase 2 reproduction | 100 cases; all eight geometry rows, common-raster means and routing/outcome counts agree |
| Physical measurements | All nine selected executions retained; means 3.84 px / 4.07% / 0.73 degrees reproduced |
| Source/evidence integrity | 115 baseline AST comparisons, 43 evidence files, 16 numeric configurations and 30 frozen entries verified |
| Local links/images and syntax | PASS: all 138 local references, 126 Python files and 30 frozen entries; no validation errors/warnings or duplicate-content groups |
| Package installation | Editable build/install and wheel build/install passed; isolated wheel geometry import passed; Robotiq notice bundled byte-identically |
| CI | PASS: hosted Python 3.10 and 3.12 runs completed successfully after merge and on the [v1.0.0 release commit](https://github.com/vedantjaiswal-git/rgbd-hybrid-visual-servoing/actions/runs/51332247725); 31 tests passed on each interpreter, with no skips. No simulator or hardware campaign was run |

The earlier 29-passed/one-skipped preparation result remains historical evidence;
the counts above are a new run after the targeted correction. Full raw replay, fresh Isaac experiments,
physical actuation and platform regressions were not run: complete campaigns,
models, HOME configuration, ROS/SDKs and equipment are not bundled. Historical
simulator helper modules may depend on non-bundled original bootstrap/learning
modules; final policy reuse deliberately avoids those top-level imports. The omitted persistent-camera worker was recovered from the unchanged private
archive and added with its original hash and only package/root-path relocation.
Its original JSONL main function passed a capture/close smoke check using an
injected fake camera; no SDK or hardware was opened. Other pre-existing platform
completeness limits remain explicit rather than replaced with invented implementations. Portable reproduction covers the included thesis results, not
new physical/simulation campaigns.

The installed Robotiq source remains unverified. Current source retention follows
the accepted qualified decision in [publication scope](publication.md). RST
publication and DOI assignment remain separate pending steps.

## Removed files

Every row below is recoverable from the baseline commit; removal is from the
active portfolio tree only.

| Original path | Reason |
| --- | --- |
| `docs/github_presentation.md` | Completed or duplicated by pyproject/current guides; baseline main preserves historical contents. |
| `docs/release_notes_v1.0.0.md` | Completed or duplicated by pyproject/current guides; baseline main preserves historical contents. |
| `environment/requirements-offline.txt` | Completed or duplicated by pyproject/current guides; baseline main preserves historical contents. |
| `historical/jacobian17/COMMIT_METADATA.json` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/IMPLEMENTATION_NOTES.md` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/PATCH_AVAILABILITY.md` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/README.md` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/RESTORE_AND_TEST.md` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/SOURCE_MANIFEST.csv` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/parent_context/phase3_real_robot/hybrid/real_io.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/parent_context/phase3_real_robot/hybrid/trajectory.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/parent_context/phase3_real_robot/scripts/hybrid/preflight_real_frozen_A6_A7_A8.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/parent_context/phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/docs/2026-10-30_P3_Jacobian17_Commissioning.md` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/hybrid/jacobian_guard_profile.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/hybrid/real_io.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/hybrid/tests/test_jacobian17_commissioning.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/hybrid/tests/test_p3_jacobian17_offline.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/hybrid/trajectory.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/scripts/diagnostics/assess_p3_jacobian17_offline.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/scripts/hybrid/preflight_real_frozen_A6_A7_A8.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `historical/jacobian17/source_snapshot/phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py` | Not final thesis controller; no original measurements; recoverable at baseline main commit. |
| `ibvs/dataset_A_v2/scripts/utils/analytical_planar_moment_interaction_matrix_6d.py` | Only referenced within the removed variant family; absent from final frozen-source chain. |
| `ibvs/dataset_A_v2/scripts/utils/numerical_planar_moment_interaction_matrix_6d.py` | Only referenced within the removed variant family; absent from final frozen-source chain. |
| `ibvs/dataset_A_v2/scripts/utils/planar_moment_ibvs_controller_6d.py` | Only referenced within the removed variant family; absent from final frozen-source chain. |
| `ibvs/dataset_A_v2/scripts/utils/planar_moment_visual_features_6d.py` | Only referenced within the removed variant family; absent from final frozen-source chain. |
| `scripts/initialise_repository.ps1` | Completed or duplicated by pyproject/current guides; baseline main preserves historical contents. |

## Renamed files

The complete register also lists all 95 moves and 14 consolidation destinations.

| Original path | Current path |
| --- | --- |
| `docs/experimental_evaluation.md` | `docs/experiments.md` |
| `docs/limitations_and_future_work.md` | `docs/limitations.md` |
| `docs/publication_and_licensing.md` | `docs/publication.md` |
| `docs/reproduction_guide.md` | `docs/reproduction.md` |
| `docs/system_architecture.md` | `docs/architecture.md` |
| `ibvs/benchmark_phase1/run_phase1_frozen_corner_ibvs_raw_start.py` | `src/rgbd_servoing/simulation/benchmark/direct_corner.py` |
| `ibvs/benchmark_phase1/run_phase1_frozen_moment_ibvs_from_handoff.py` | `src/rgbd_servoing/simulation/benchmark/handoff_moment.py` |
| `ibvs/benchmark_phase1/run_phase1_frozen_moment_ibvs_raw_start.py` | `src/rgbd_servoing/simulation/benchmark/direct_moment.py` |
| `ibvs/benchmark_phase1/run_phase1_paired_a3_a4_a5.py` | `src/rgbd_servoing/simulation/benchmark/one_shot_comparison.py` |
| `ibvs/dataset_A_v2/scripts/run_decoupled_centroid_area_ibvs_sample_0001_v8_late_plane_normal_control.py` | `src/rgbd_servoing/simulation/cube/joint_scaling.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_open_loop_initializer_sample_0001.py` | `src/rgbd_servoing/simulation/cube/geometric_initializer.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_corner_ibvs.py` | `src/rgbd_servoing/simulation/cube/corner_refinement.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1.py` | `src/rgbd_servoing/simulation/cube/adaptive_corner_goal.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_30_step_diagnostic_v1.py` | `src/rgbd_servoing/simulation/cube/moment_diagnostics.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1.py` | `src/rgbd_servoing/simulation/cube/moment_convergence.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_five_step_v1.py` | `src/rgbd_servoing/simulation/cube/moment_steps.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1.py` | `src/rgbd_servoing/simulation/cube/moment_observation.py` |
| `ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1.py` | `src/rgbd_servoing/simulation/cube/moment_prediction.py` |
| `ibvs/dataset_A_v2/scripts/run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py` | `src/rgbd_servoing/simulation/cube/corner_control.py` |
| `ibvs/dataset_A_v2/scripts/run_learned_coarse_goal_pose_sample_0001.py` | `src/rgbd_servoing/simulation/cube/pose_setter.py` |
| `ibvs/dataset_A_v2/scripts/run_phase1_A6_dataset_A_v13_d4_supervisor.py` | `src/rgbd_servoing/simulation/cube/a6_geometry.py` |
| `ibvs/dataset_A_v2/scripts/run_phase1_A7_dataset_a_a6_endpoint_corner.py` | `src/rgbd_servoing/simulation/cube/a7_corner.py` |
| `ibvs/dataset_A_v2/scripts/run_phase1_A8_dataset_a_a6_endpoint_d4_moment.py` | `src/rgbd_servoing/simulation/cube/a8_moment.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/diagnose_sample_0014_geometric_handoff_c2_yaw_correction_v1.py` | `src/rgbd_servoing/simulation/cuboid/handoff_geometry.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/diagnose_sample_0047_controller_aware_handoff_candidates_v1.py` | `src/rgbd_servoing/simulation/cuboid/handoff_candidates.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/run_analytical_goal_closed_loop_initializer_dataset_B_v12_strict_instantaneous_completion_experiment.py` | `src/rgbd_servoing/simulation/cuboid/geometric_engine.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor.py` | `src/rgbd_servoing/simulation/cuboid/geometric_supervisor.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/run_moment_ibvs_4d_all_50_frozen_150_v1.py` | `src/rgbd_servoing/simulation/cuboid/moment_campaign.py` |
| `ibvs/dataset_B_fixed_cuboid/scripts/validate_moment_ibvs_on_dataset_B_observations.py` | `src/rgbd_servoing/simulation/cuboid/depth_geometry.py` |
| `ibvs/phase2_same_class_generalization/scripts/phase2_policy_v1.py` | `src/rgbd_servoing/simulation/generalisation/scripts/policy.py` |
| `ibvs/phase2_same_class_generalization/scripts/run_phase2_continuous_live_pipeline_v1.py` | `src/rgbd_servoing/simulation/generalisation/scripts/pipeline.py` |
| `ibvs/phase2_same_class_generalization/scripts/run_phase2_local_moment_from_endpoint_v1.py` | `src/rgbd_servoing/simulation/generalisation/scripts/local_refinement.py` |
| `isaac/scripts/extract_top_surface_features_rgbd_finalised_sim.py` | `src/rgbd_servoing/perception/simulation_features.py` |
| `isaac/scripts/extract_top_surface_features_rgbd_real.py` | `src/rgbd_servoing/perception/robot_features.py` |
| `phase3_real_robot/scripts/diagnostics/commission_rst_robotiq_gripper.py` | `src/rgbd_servoing/robot/scripts/diagnostics/commission_gripper.py` |
| `phase3_real_robot/scripts/diagnostics/compare_frozen_vs_corrected_d4_current_snapshot.py` | `src/rgbd_servoing/robot/scripts/diagnostics/compare_square_derivative.py` |
| `phase3_real_robot/scripts/diagnostics/diagnose_precision_pregrasp_grasp_geometry.py` | `src/rgbd_servoing/robot/scripts/diagnostics/grasp_geometry.py` |
| `phase3_real_robot/scripts/grasp/control_robotiq_gripper.py` | `src/rgbd_servoing/robot/scripts/grasp/control_gripper.py` |
| `phase3_real_robot/scripts/grasp/run_blue_p0_grasp.py` | `src/rgbd_servoing/robot/scripts/grasp/grasp_blue.py` |
| `phase3_real_robot/scripts/grasp/run_green_p0_grasp.py` | `src/rgbd_servoing/robot/scripts/grasp/grasp_green.py` |
| `phase3_real_robot/scripts/grasp/run_red_p0_grasp.py` | `src/rgbd_servoing/robot/scripts/grasp/grasp_red.py` |
| `phase3_real_robot/scripts/hybrid/preflight_real_frozen_A6_A7_A8.py` | `src/rgbd_servoing/robot/scripts/hybrid/preflight.py` |
| `phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py` | `src/rgbd_servoing/robot/scripts/hybrid/position.py` |
| `phase3_real_robot/scripts/robot_setup/run_real_d4_guarded_closed_loop.py` | `src/rgbd_servoing/robot/scripts/robot_setup/guarded_square.py` |

## Additional recovered dependency

`src/rgbd_servoing/robot/scripts/diagnostics/persistent_kinect_worker.py` is the
archived authored worker required by the retained persistent camera client.
It was missing from the baseline candidate. Its archive-relative source, original
SHA-256 and derivative hash are recorded in `source_inventory.csv` and
`cleanup_relocations.json`. Only the package import and root depth change; no
camera or control behaviour is rewritten. The archive itself is unchanged.

## Review artifacts

The local `build/cleanup_audit/complete_review.patch` contains a file-grouped
unified diff, including untracked replacement files and the recovered worker.
`build/cleanup_audit/changed_files.csv` lists exact changed paths. These generated
review artifacts are ignored and are not added to the public repository. At the pre-merge review, the
index was unchanged; unstaged Git status showed relocations as deletions and
untracked replacements until staging enabled rename detection.

## Final targeted correction

The A3/A4/A5 coordinator's split-literal A4 path now resolves to
`src/rgbd_servoing/simulation/cube/adaptive_corner_goal.py`.
`tests/test_entry_points.py` imports only the safe coordinator and asserts that
all three actual runner paths exist under the repository root. A simulated missing
A4 path is also used as a negative control during local validation.

Historical dependency gaps in `guarded_square.py`, `baseline_wrappers.py` and the
earlier `manifest.py` controller registry are labelled in source comments and the
[execution-status map](architecture.md#execution-status). Their useful helpers
remain unchanged. The content licence removes only the deleted `environment/`
directory reference; MIT, CC BY 4.0 scope and third-party notices are preserved.

The workflow is configured for Python 3.10 and 3.12, editable installation,
NumPy through the project dependency and explicit headless OpenCV. Commands cover
portable tests (including the new path regression), offline result reproduction,
cleanup integrity and publication validation. At the time of this pre-merge review, the correction was an uncommitted
working-tree revision and hosted Actions success was not yet established. Local
execution used Python 3.12.14 with NumPy 2.3.5 and skipped OpenCV integration.
The subsequent post-merge hosted results are recorded at the top of this document.
Python 3.10 grammar checks do not establish Python 3.10 runtime execution. No
simulator, ROS hardware, camera or gripper campaign is run.
