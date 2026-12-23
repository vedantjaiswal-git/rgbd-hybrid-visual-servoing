# Architecture and implementation map

The editable research package lives in `src/rgbd_servoing`. Results, photographs
and measured inputs stay separate from code. The cleanup changes source paths
and imports, while preserving numerical formulas and experimental evidence.

| Directory | Purpose |
| --- | --- |
| `src/rgbd_servoing/perception/` | Simulation and physical RGB-D feature extraction |
| `src/rgbd_servoing/simulation/benchmark/` | A1-A8 definitions, wrappers, endpoint contracts and metrics |
| `src/rgbd_servoing/simulation/cube/` | Square-top adapters, initialisation and corner/moment refinement |
| `src/rgbd_servoing/simulation/cube/utils/` | Shared moments, analytical goals, interaction matrices and control |
| `src/rgbd_servoing/simulation/cuboid/` | Receding geometry, candidate selection and rectangular-top control |
| `src/rgbd_servoing/simulation/generalisation/` | Frozen Phase 2 deployment policy and live pipeline |
| `src/rgbd_servoing/robot/adapters/` | Association, camera transforms and UR10 Jacobian mapping |
| `src/rgbd_servoing/robot/hybrid/` | Frozen policy, observations, trajectories and execution guards |
| `src/rgbd_servoing/robot/grasp/` | Separate descent/closure/lift, surface reconstruction and Robotiq RTU |
| `src/rgbd_servoing/robot/scripts/` | Preflight, positioning, grasp and commissioning entry points |
| `src/rgbd_servoing/robot/config/` | Recorded protocol settings and frozen source/parameter manifests |
| `datasets/`, `media/`, `results/` | Measured RGB-D, original photographs/figures and curated results |
| `tests/`, `scripts/` | Portable tests, capture, reproduction and validation |
| `docs/`, `provenance/`, `LICENSES/` | Research guides, source identities and third-party terms |

## Final research source

Paths below are relative to `src/rgbd_servoing/`.

| Responsibility | Implementation |
| --- | --- |
| RGB-D perception | `perception/simulation_features.py`, `robot_features.py`; physical `robot/adapters/perception/real_target_association.py` |
| Geometric features | `simulation/cube/utils/moment_visual_features.py`, `d4_edge_moment_ibvs.py` |
| Analytical goals | `simulation/cube/utils/geometry_adaptive_visual_goal.py`; `simulation/benchmark/analytical_goal.py` |
| A1/A2 direct control | `simulation/benchmark/direct_corner.py`, `direct_moment.py` |
| A3/A4/A5 comparisons | `simulation/benchmark/one_shot_comparison.py`, `handoff_moment.py` |
| A6 receding geometry | `simulation/cuboid/geometric_engine.py`, `geometric_supervisor.py`, `utils/`; cube `simulation/cube/a6_geometry.py` |
| A7/A8 comparisons | `simulation/cube/a7_corner.py`, `a8_moment.py`; cuboid `moment_campaign.py` |
| Conditional Phase 2 | `simulation/generalisation/scripts/policy.py`, `pipeline.py`, `local_refinement.py` and frozen JSON policy |
| Physical frozen policy | `robot/hybrid/frozen_source.py`, `frozen_policy.py` |
| ROS / UR10 execution | `robot/hybrid/real_io.py`, `real_kinematics.py`, `trajectory.py`; `robot/scripts/hybrid/preflight.py`, `position.py` |
| Grasp integration | `robot/scripts/grasp/grasp_blue.py`, `grasp_green.py`, `grasp_red.py`; `robot/grasp/` |

A7 and A8 independently refine an A6 endpoint. The Phase 2 deployed policy is A6
with conditionally admitted moment refinement. See [methodology](methodology.md)
and [experiment protocols](experiments.md).

## Execution status

The source map identifies the final research implementation; it does not imply
that every preserved module is an independently executable application.

| Status | Entry points or modules | Requirements / boundary |
| --- | --- | --- |
| Supported portable checks | Root `scripts/reproduce_results.py`, `verify_cleanup.py`, `validate_release.py` and `tests/` | Source-tree installation; NumPy for geometry tests, OpenCV for optional integration; no simulator or hardware |
| Final Phase 1 experiment sources | `simulation/benchmark/direct_corner.py`, `direct_moment.py`, `one_shot_comparison.py`, `handoff_moment.py` | Isaac runtime, complete dataset inputs and legitimate platform assets; not a portable campaign supplied by this release |
| Final Phase 2 experiment sources | `simulation/generalisation/scripts/pipeline.py`, `local_refinement.py` and `policy.py` | Frozen policy plus matching Isaac scene/data configuration for live execution |
| Final physical experiment sources | `robot/scripts/hybrid/preflight.py`, `position.py` and `robot/scripts/grasp/` | ROS/controllers, Kinect/Robotiq dependencies, HOME/goal/model inputs and commissioned hardware; historical preflight branch checks remain in place |
| Historical/internal commissioning support | `robot/scripts/robot_setup/guarded_square.py` | Retained `check_guards` is used by a research regression. Referenced `run_d4_joint_velocity_shadow_current_snapshot.py` and `first_ibvs_qdot_step.py` are not bundled; this wrapper cannot execute independently here |
| Historical first-pass wrapper contracts | `simulation/benchmark/baseline_wrappers.py` | Includes an unavailable `run_direct_initial_ibvs_any_sample_clean.py` reference; not the final A1/A2 runnable adapter map |
| Historical manifest tooling | `simulation/benchmark/manifest.py` | Earlier `CONTROLLERS` registry includes unavailable raw-start and `run_v13_endpoint_ibvs_validation.py` sources; use the final source map above for current entry points |

Do not replace missing historical dependencies with a different controller merely
to make a wrapper run. Selected helpers and historical contracts remain useful
research context. Portable validation reproduces the published endpoint results;
it does not certify execution of these platform campaigns.

## Retained helper chain

`frozen_source.py` selects named functions and same-file dependencies from 30
manifested sources without importing simulator-owning modules. Earlier one-step,
multi-step, prediction and diagnostic runners contribute observation functions,
classification logic or constants. `handoff_geometry.py` and
`handoff_candidates.py` supply the actual predictor and candidate evaluation.
`joint_scaling.py`, `corner_control.py` and `pose_setter.py` also supply reused
helpers despite their development origins. Keeping these complete modules
preserves context without rewriting the scientific implementation.

Physical diagnostics remain because commissioning, projection comparison and
grasp-geometry functions are referenced by current code. Configuration variants
encode distinct depth, precision and execution protocols. Optional research tests
under `robot/hybrid/tests/` require additional campaign/platform fixtures.

The isolated Jacobian17 snapshot and unused six-DOF helper family remain
recoverable at the unchanged main baseline in the
[complete disposition register](../provenance/cleanup_disposition.csv). They are
outside the final controller dependency chain. Original PDF/PNG figure pairs
remain for vector export and browser preview. Scientific sample identifiers
remain intact in experimental evidence and run records.

Robot models, scenes, private campaign inputs and installed drivers are separate
platform prerequisites. See [setup and reproduction](reproduction.md).

The frozen parameter inventory retains its historical expression strings, source
paths and hashes; only its link to the current manifest changes. Use the current
source manifest for relocated candidate paths/hashes. Historical preflight branch
checks and lab fixtures are preserved, not relaxed to make a portable hardware
commissioning pass appear successful.
