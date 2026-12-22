# Repository structure

Scientific namespaces are preserved to keep provenance and source references
meaningful. Navigation directories point to those implementations rather than
duplicating algorithms.

| Directory | Contents |
| --- | --- |
| `ibvs/benchmark_phase1/` | A1–A8 benchmark definitions, metrics, manifests and wrappers |
| `ibvs/dataset_A_v2/` | Cube experiments and shared goal/feature/control helpers |
| `ibvs/dataset_B_fixed_cuboid/` | Cuboid experiments and geometric supervision |
| `ibvs/phase2_same_class_generalization/` | Frozen deployment/routing and generalisation runners |
| `isaac/scripts/` | Simulated and physical RGB-D feature extraction |
| `phase3_real_robot/adapters/` | Target association, optical transforms and UR10 kinematics |
| `phase3_real_robot/hybrid/` | Frozen-source reuse, geometry, policy, observations and bounded execution |
| `phase3_real_robot/grasp/` | Blue/green/red surface planning, contact and lift integration |
| `phase3_real_robot/config/` | Frozen policy, empirical transforms and research task settings |
| `phase3_real_robot/scripts/` | Preflight, positioning, grasp and diagnostic entry points |
| `simulation/`, `real_robot/`, `shared/` | Research navigation into the preserved source |
| `results/` | Numerical evidence, results summary and original figures |
| `media/` | Original simulation observations and physical progressions |
| `datasets/` | Representative measured RGB-D and data availability |
| `docs/` | Methodology, architecture, experiments, setup and limitations |
| `environment/` | Portable requirements and recorded platform versions |
| `.github/workflows/` | Portable Python CI; no simulator or hardware execution |
| `tests/`, `scripts/` | Portable tests, reproduction, environment check and validator |
| `historical/jacobian17/` | Isolated experimental snapshot and parent context |
| `provenance/`, `LICENSES/` | Source identities, licence scope and third-party notices |

Root entry points: [README](../README.md), [citation](../CITATION.cff),
[MIT software licence](../LICENSE), [content licence](../LICENSE-CONTENT.md),
[third-party notices](../THIRD_PARTY_NOTICES.md), [package metadata](../pyproject.toml).
Generated `build/`, local environments/configuration and Git internals are omitted.

Presentation/release documents: [draft v1.0.0 notes](release_notes_v1.0.0.md) and
[GitHub metadata settings](github_presentation.md).
