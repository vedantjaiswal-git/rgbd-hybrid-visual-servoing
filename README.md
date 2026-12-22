# RGB-D Hybrid Visual Servoing for Robotic Grasping

**Master's Thesis Research · Technische Universität Dortmund · Germany · 2026**

This repository contains the research implementation and experimental evaluation developed for my Master's thesis at TU Dortmund: **“An RGB-D-Based Hybrid Visual Servoing Framework for Object Grasping with an Eye-in-Hand Robot.”**

The work investigates how an **eye-in-hand RGB-D camera** can guide a **Universal Robots UR10** towards precise pre-grasp alignment of known cuboidal objects. It combines computer vision, geometric feature extraction, analytical visual-goal generation and image-based visual servoing (IBVS), evaluated in **NVIDIA Isaac Sim** and through **physical robot experiments**.

**Vedant Vinod Jaiswal · MSc Automation & Robotics** · [Results](results/summary.md) · [Methodology](docs/methodology.md) · [Source architecture](docs/system_architecture.md) · [Reproduction](docs/reproduction_guide.md)

<table>
<tr><th>Initial configuration</th><th>Precision pre-grasp</th><th>Grasp and lift</th></tr>
<tr><td><img src="media/real_robot/green_home.png" width="230" alt="Physical UR10 and green cuboid in the initial configuration"></td><td><img src="media/real_robot/green_pregrasp.png" width="230" alt="Physical UR10 after visual pre-grasp alignment"></td><td><img src="media/real_robot/green_lift.png" width="230" alt="Green cuboid acquired and lifted by the UR10"></td></tr>
</table>

Original thesis Figure 5.4 photographs: one representative progression. The separate grasp-and-lift extension follows accepted visual positioning; contact motion is not continuously corrected by vision. [All three object progressions](media/README.md).

## Results at a glance

| Evaluation | Population and outcome |
| --- | --- |
| **Positioning architecture comparison** | A1–A8 on two fixed geometries. A8 mean centroid error: **3.50 px** cube / **4.65 px** rectangular cuboid. |
| **Frozen-policy generalisation in simulation** | **100 additional configurations** across eight known geometries: 90 strict geometric completions, 10 analytical-refinement admissions and **93 numerical acceptances**. |
| **Operational simulation assessment** | **97 of the same 100 endpoints** were separately assessed as operationally aligned. This is distinct from numerical acceptance. |
| **Physical UR10 demonstrations** | **Nine selected successful executions**, three geometries. Mean terminal positioning errors: **3.84 px centroid**, **4.07% area**, **0.73° orientation**. This selected set does not estimate a physical success rate. |

The Phase 1 dataset contains **794 endpoint observations**. Cube A6–A8 statistics use 48 positioning-initiated cases; other groups use 50. Cube A2 retains two explicitly qualified last-valid observations before failed terminal captures. Different initialisation, budgets and stopping criteria mean A1–A8 are **not an equal-budget causal ablation**. [Evaluation definitions](docs/experimental_evaluation.md) · [Complete results](results/summary.md).

## Research problem and approach

Predefined robot motion alone cannot compensate for changes in the observed object–camera configuration. Direct local visual control can also be sensitive to initial alignment, feature geometry and depth quality. This research combines **receding geometric positioning** for larger corrections with **conditionally admitted analytical IBVS** for residual alignment.

The evaluated method uses known dimensions and analytical geometry. Its final reference generator and controller are not learned models; legacy filenames containing “learned” reflect analytical helpers reused from development work.

```mermaid
flowchart TD
    T["Known geometry and grasp task"] --> G["Fixed analytical visual goal"]
    O["Fresh RGB-D and actual joints"] --> P["Perception, features and geometry"]
    G --> S{"Active stage and validity"}
    P --> S
    S -->|geometric| C["Receding geometric positioning"]
    S -->|admitted analytical| I["Moment-based IBVS refinement"]
    C --> D{"Correction or endpoint?"}
    I --> D
    D -->|correction| M["Bounded robot mapping and execution"]
    D -->|eligible handoff| S
    D -->|accepted| A["Accepted pre-grasp"]
    D -->|classified stop| F["Non-completion"]
    M --> O
    A --> L["Separate descent, closure and lift"]
```

### Technical contributions

- **RGB-D perception:** segmentation, target association, planar reconstruction and explicit separation of measured depth from inferred geometry.
- **Geometry-aware features:** region moments for centroid and scale, C2 principal-axis orientation for rectangles and C4 edge-harmonic orientation for square tops.
- **Analytical visual goals:** task-conditioned references computed from dimensions, intrinsics and grasp/mounting geometry.
- **Hybrid positioning:** bounded finite-motion prediction, candidate selection, fresh achieved-state feedback and conditional moment-based IBVS with reliability scaling and damped inversion.
- **Physical integration:** Azure Kinect acquisition, ROS1 joint/action interfaces, PyKDL kinematics, bounded UR10 execution and monitored Robotiq grasp sequencing.
- **Evaluation:** frozen comparison populations, common endpoint metrics, physical observations and explicit failure analysis.

### Compared positioning architectures

| Family | Configurations | Research role |
| --- | --- | --- |
| Direct analytical control | A1 corner / A2 moment IBVS | Local control from the raw initial state |
| One-shot geometry | A3 handoff; independent A4 corner / A5 moment refinement | Initialisation followed by local refinement |
| Receding geometry | A6; independent A7 corner / A8 moment refinement | Feedback-driven positioning and endpoint refinement comparisons |
| Frozen generalisation policy | A6 with conditional A8 | Additional dimensions and poses within known cuboid families |

A7 and A8 are independent comparisons, not sequential stages. [Definitions, budgets and acceptance criteria](docs/simulation_implementation.md).

![Original thesis Phase 1 terminal-error distributions](results/figures/phase1_terminal_errors.png)

Submitted thesis Figure 5.2: common centroid, relative raster-area and symmetry-aware orientation errors. [Figure catalogue and original PDFs](results/figures/README.md).

## Implementation and engineering skills

| Area | Technologies and implementation |
| --- | --- |
| Computer vision | Python, OpenCV, RGB-D registration, segmentation, moments, geometric validation and association |
| Geometry and control | NumPy, analytical projection, interaction matrices, damped inversion and finite-motion prediction |
| Robot software | ROS1 Noetic, PyKDL FK/Jacobian/IK, measured joint feedback, trajectory interfaces, timestamps and execution guards |
| Sensing and grasping | Azure Kinect DK / pyk4a, PySerial, Robotiq RTU contact/status handling and separate descent/lift sequencing |
| Simulation and evaluation | NVIDIA Isaac Sim, frozen policies, endpoint selection and reproducible CSV/JSON analysis |
| Software engineering | Portable unit tests, source provenance, platform contracts, separate environments and offline CI |

Original namespaces are retained so the implementation and experimental provenance remain traceable.

| Start here | Implementation and detail |
| --- | --- |
| [Simulation](simulation/README.md) | `ibvs/` controllers, benchmarks and generalisation; `isaac/` perception |
| [Physical UR10](real_robot/README.md) | `phase3_real_robot/` adapters, kinematics, hybrid control, trajectories and grasping |
| [Methodology](docs/methodology.md) / [architecture](docs/system_architecture.md) | Features, goals, policy and source-module responsibilities |
| [Results](results/summary.md) / [data](datasets/README.md) | Measurements, representative RGB-D, original figures and photographs |
| [Reproduction](docs/reproduction_guide.md) / [setup](environment/README.md) | Portable analysis versus platform-specific prerequisites |
| [Historical Jacobian17](historical/jacobian17/README.md) / [provenance](provenance/README.md) | Isolated historical experiment and source identities |
| [Repository structure](docs/repository_tree.md) | Directory map |

## Reproduce the offline results

Use **Python 3.10+**, from the repository root. Activate the environment using the platform-specific instructions in [setup](environment/README.md) before installing.

```bash
python -m venv .venv
# Activate the environment before the commands below.
python -m pip install -e .
python scripts/check_environment.py
python -m unittest discover -s tests -v
python scripts/reproduce_results.py --output build/reproduced
python scripts/validate_release.py --publication
```

Table reproduction and static validation also run with the standard library alone. NumPy enables geometry tests. To enable the optional OpenCV feature/control integration, install `python -m pip install -e ".[image]"`. [Test coverage and historical baseline](tests/README.md).

The [CI workflow](.github/workflows/portable-research.yml) is configured for Python 3.10 and 3.12 on Linux with headless OpenCV. It does not start Isaac, connect to ROS or access hardware. Configuration alone is not evidence of a passing hosted run.

Full raw replay, fresh simulation and physical reproduction require additional data, platform assets and commissioned equipment. The historical ROS1 Python 3.8.10 and Isaac Python 3.11 runtimes are separate from the portable package. Inspect platform-owning scripts before invoking them, including `--help`.

## Limitations and future work

The demonstrated scope is stationary cuboids with known dimensions, planar square/rectangular tops and adequate segmented/depth support. It does not establish arbitrary-shape generalisation, global convergence or unrestricted six-DOF regulation. Segmentation, incomplete near-range depth, empirical mounting calibration and local convergence remain practical limitations.

Red-object reconstruction uses measured table support and known height; inferred object geometry is not new sensor depth. Contact motion follows accepted positioning and is planned and monitored separately from visual control. Nine selected successes do not establish population reliability or independent metric object-lift accuracy.

Future work includes broader geometry, robust sensing, systematic calibration, residual coordination, larger disturbed trials and visual feedback during contact. [Full limitations](docs/limitations_and_future_work.md).

## Academic information

| Item | Details |
| --- | --- |
| Academic work and programme | Master's thesis, MSc Automation & Robotics |
| Institution | Technische Universität Dortmund |
| Country | Germany |
| Official submitted thesis title | *An RGB-D-Based Hybrid Visual Servoing Framework for Object Grasping with an Eye-in-Hand Robot* |
| Research area | Robotics, computer vision and visual servoing |
| Physical platform | Universal Robots UR10 with eye-in-hand Azure Kinect DK |
| Simulation platform | NVIDIA Isaac Sim |
| Main software technologies | Python, ROS1 Noetic, OpenCV, NumPy, PyKDL, pyk4a and PySerial |
| Submission / defence | 2 December 2026 / 14 December 2026 |

The submitted thesis is the academic reference. Its final title is used here; the original A&R assignment described an earlier development-stage topic. The thesis PDF, assignment document, student identifiers and signatures are not distributed in this repository.

Research conducted at the Institute of Control Theory and Systems Engineering / Regelungssystemtechnik. Academic supervisor: **Apl. Prof. Dr. Frank Hoffmann**; responsible professor: **Prof. Torsten Bertram**. [Acknowledgements](ACKNOWLEDGEMENTS.md) · [Scientific references](docs/references.md).

## Citation, licensing and publication

Use [CITATION.cff](CITATION.cff) to cite the thesis and identify the software revision.

- **Author's software:** [MIT](LICENSE).
- **Author's documentation, figures, photographs and curated data:** [CC BY 4.0](LICENSE-CONTENT.md).
- **Third-party material:** retains its terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), including Robotiq BSD-3-Clause attribution. The exact historical installed Robotiq identity remains unverified; no rights to the unavailable installed RST package are granted.

The source is [public on GitHub](https://github.com/vedantjaiswal-git/rgbd-hybrid-visual-servoing). RST/institutional publication remains pending; no DOI is recorded. **v1.0.0** is proposed as the first frozen research release, subject to review of the [draft release notes](docs/release_notes_v1.0.0.md). No tag or GitHub release is implied. [Publication scope](docs/publication_and_licensing.md).
