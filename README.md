# RGB-D Hybrid Visual Servoing for Robotic Grasping

**Perception → geometric positioning → analytical visual refinement → physical grasping.**

Vedant Vinod Jaiswal · MSc Automation & Robotics · Technische Universität Dortmund · 2026

An eye-in-hand RGB-D framework for precise pre-grasp positioning of known cuboidal objects. The project connects segmentation, symmetry-aware visual features, analytical grasp-goal generation, receding geometric control, moment-based image-based visual servoing (IBVS), simulation evaluation and physical UR10 execution.

**MSc research portfolio · 2026 · local release candidate `0.1.0-rc.1`**

Authored software: [MIT](LICENSE). Authored documentation, figures and data:
[CC BY 4.0](LICENSE-CONTENT.md). The Robotiq adapter is retained with
[qualified third-party attribution](THIRD_PARTY_NOTICES.md); its exact historical
installed-source identity remains unverified. No remote publication has been performed.

<table>
<tr><td><img src="media/real_robot/green_home.png" width="210" alt="Original initial physical configuration"></td><td><img src="media/real_robot/green_pregrasp.png" width="210" alt="Achieved precision pre-grasp"></td><td><img src="media/real_robot/green_lift.png" width="210" alt="Recorded physical grasp and lift"></td></tr>
<tr><td>Initial configuration</td><td>Visual pre-grasp alignment</td><td>Separate grasp-and-lift extension</td></tr>
</table>

Original thesis Figure 5.4 photographs. These show selected successful executions, not an unbiased physical success-rate experiment. See the [full three-object progression](media/README.md).

## Research contributions

- RGB-D segmentation, target association and planar reconstruction with measured-depth validity checks.
- Region moments for centroid/scale; rectangular C2 principal-axis and square C4 edge-harmonic orientation.
- Analytical task-conditioned reference generation from dimensions, intrinsics and grasp/mounting geometry.
- Bounded finite-motion prediction, candidate selection and receding achieved-state feedback.
- Conditional moment-based IBVS with reliability scaling, interaction matrices and damped inversion.
- UR10/ROS1 integration, Azure Kinect acquisition, PyKDL kinematics, bounded trajectories and Robotiq grasp sequencing.
- Frozen evaluation populations, authentic physical evidence, failure analysis and isolated historical Jacobian17 source.

The final evaluated method is analytical geometry/control, not a learned goal model or an arbitrary-object, unrestricted six-DOF grasping system. Legacy filenames and their roles are explained in the source map.

## Architecture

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

Refinement is conditional; completion and feedback follow the active protocol. Physical descent/lift is geometrically planned rather than continuously visually corrected during contact.

## Selected results

| Study | Population / definition | Recorded finding |
| --- | --- | --- |
| Comparative simulation | A1–A8; two fixed geometries, nominally 50 cases per geometry/configuration | A8 mean centroid error: 3.50 px cube / 4.65 px cuboid |
| Same-class generalisation | 100 additional cases over eight known geometries | 90 strict A6 completions; 10 A8 admissions; 93 numerical acceptances |
| Operational simulation assessment | Separate written adjudication of the same 100 cases | 97 operationally aligned endpoints |
| Physical UR10 demonstration | Nine selected successful executions, three geometries | Mean terminal errors: 3.84 px centroid, 4.07% area, 0.73° orientation |

Different initialisation, budgets and stopping criteria mean A1–A8 are **not an equal-budget causal ablation**. Cube A6–A8 terminal statistics use 48 positioning-initiated cases; the final Phase 1 endpoint population contains 794 rows. Cube A2 explicitly retains two last-valid observations before failed terminal captures, preserving that qualifier. Numerical acceptance, manual operational alignment and physical object acquisition remain distinct outcomes.

![Original thesis Phase 1 terminal-error distributions](results/figures/phase1_terminal_errors.png)

Source: submitted thesis Table 5.1 / Figure 5.2. [Evaluation definitions](docs/experimental_evaluation.md) explain denominators, endpoint selection, derivative limitations and failure mechanisms.

For all A1–A8 means/medians, geometry-specific generalisation counts and the nine
physical records, see the [results summary](results/summary.md). The
[architecture comparison](docs/simulation_implementation.md) records distinct
budgets and acceptance criteria. Original figures are indexed in the
[figure catalogue](results/figures/README.md).

## Repository navigation

Original scientific namespaces are retained; navigation directories do not duplicate working algorithms.

| Location | Content |
| --- | --- |
| [Overview](docs/research_overview.md) / [Methodology](docs/methodology.md) | Questions, contributions, features, goals, A6 and A8 |
| [Architecture](docs/system_architecture.md) | Actual source-module and data-flow map |
| [Simulation](simulation/README.md), `ibvs/`, `isaac/` | Frozen algorithms, benchmark infrastructure and perception |
| [Real robot](real_robot/README.md), `phase3_real_robot/` | Perception, kinematics, control, interfaces, grasping and original tests |
| [Results](results/README.md) | 794 Phase 1 endpoints, 100 Phase 2 cases, nine physical records and original figures |
| [Datasets](datasets/README.md) | Data scope and larger-data availability |
| [Historical Jacobian17](historical/jacobian17/README.md) | Separate experimental snapshot and parent context |
| [Reproduction](docs/reproduction_guide.md) | Offline analysis, tests and platform prerequisites |
| [Provenance](provenance/README.md) | Original/candidate hashes, transformations and approvals |

## Offline quick start

From the repository root, create and activate a Python 3.10+ environment as
described in [setup](environment/README.md), then install the portable package:

```bash
python -m pip install -e .
# Optional image/feature integration:
python -m pip install -e ".[image]"
```

Python 3.10+ is the portable inspection target; preparation uses Python 3.12. Original robot Python 3.8.10/ROS1 Noetic and Isaac runtimes are separate environments.

```bash
python scripts/check_environment.py
python scripts/reproduce_results.py --output build/reproduced
python -m unittest discover -s tests -v
python scripts/validate_release.py
```

Table reproduction uses the standard library. Geometry tests use NumPy when available. Image/integrated control modules additionally need OpenCV; physical integration requires ROS1, PyKDL, camera SDK, authorised models and commissioned hardware. See [environments](environment/README.md). Offline tools do not construct camera, simulator, robot or gripper interfaces. Original experiment scripts may initialise platforms at import/startup: inspect them before invoking even command-line help.

## Limitations

Known dimensions, planar square/rectangular tops, stationary objects and adequate segmented support are assumptions. Red-object tabletop reconstruction uses known height and inferred geometry, not new measurements. Mounting calibration is empirical, not certified hand–eye/TCP calibration. Robot models/drivers and simulator scenes remain separate platform dependencies. No arbitrary-shape generalisation, unbiased physical success rate or closed-loop visual contact manipulation is claimed. See [limitations](docs/limitations_and_future_work.md).

## Citation and licensing

[CITATION.cff](CITATION.cff) identifies the thesis: *An RGB-D-Based Hybrid Visual Servoing Framework for Object Grasping with an Eye-in-Hand Robot*, Vedant Vinod Jaiswal, TU Dortmund, submitted 2 December 2026; defence 14 December 2026. No public URL or DOI is invented.

The author selected MIT / CC BY 4.0 on 22 December 2026. Third-party elements
retain their own terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
`python scripts/validate_release.py --publication` reports unresolved included-file
decisions separately from technical failures. See the
[publication scope](docs/publication_and_licensing.md).
