# Setup and reproduction

## Portable analysis

Use Python 3.10+ from the repository root. The package declares NumPy in
`pyproject.toml`; the optional `image` extra supplies OpenCV.

```bash
python -m venv .venv
# Bash: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python scripts/check_environment.py
python -m unittest discover -s tests -v
python scripts/reproduce_results.py --output build/reproduced
python scripts/verify_cleanup.py
python scripts/validate_release.py --publication
```

If PowerShell activation is disabled, invoke `.venv\Scripts\python.exe` directly.
Table analysis, cleanup integrity and static validation use the standard library.
NumPy enables geometry tests. Install `python -m pip install -e ".[image]"` for
feature/control integration; do not mix GUI and headless OpenCV distributions.
The source-tree editable installation is supported. A wheel alone is not a
self-contained robot/simulator application: source manifests and research data
are repository-relative.

| Reproduction level | Included inputs and claim |
| --- | --- |
| Endpoint/table analysis | 794 Phase 1 observations, 100 Phase 2 cases/common-raster endpoints, nine selected physical records; all 96 Phase 1 statistics, eight Phase 2 geometry rows, routing/outcome counts and physical means |
| Numerical tests | Retained geometry and original damped-SVD helpers with synthetic test inputs |
| Measured sample checks | Two genuine registered RGB/depth pairs; shape, finite values and original byte identities |
| Raw campaign replay | Requires matching masks, references, intrinsics and complete raw observations beyond the representative samples |
| Fresh simulation | Requires Isaac runtime, legitimate scenes/models, prim configuration and full dataset inputs |
| Physical reproduction | Requires commissioned UR10/Kinect/Robotiq, controllers, calibration and authorised operator |

Outputs go to ignored `build/`. The reproduction script rejects output paths
outside that directory and checks reported table rounding. Numerical acceptance
and manual operational assessment are separate. See [results](../results/summary.md)
and [protocols](experiments.md).

## Test scope and CI

| Portable tests | Coverage |
| --- | --- |
| `tests/test_offline_reproduction.py` | Populations, routing, outcome definitions and selected physical means |
| `tests/test_numerical_helpers.py` | Geometry constraints, damped inversion; optional OpenCV module integration |
| `tests/test_release_integrity.py` | All table comparisons, frozen manifest paths, RGB-D sample validity and malformed-input rejection |
| `tests/test_entry_points.py` | Resolves the A3/A4/A5 coordinator's actual paths and fails if any runner is missing |

Synthetic fixtures are tests, not new experimental evidence. The damped-inverse
test compiles the original function AST in isolation. The historical preparation
baseline on 22 December 2026 was **29 passed and one skipped**, with Python 3.12.14
and NumPy 2.3.5; new results are recorded in [cleanup review](cleanup_review.md).

The optional research regressions in
`src/rgbd_servoing/robot/hybrid/tests/` also need OpenCV and non-bundled HOME/model,
goal and campaign fixtures. They remain source for research inspection rather
than part of portable discovery. Do not substitute invented evidence for them.

[CI](../.github/workflows/portable-research.yml) configures Python 3.10 and 3.12 on
Linux, installs the editable package plus headless OpenCV, then runs portable
tests, table reproduction, cleanup integrity and publication validation. It opens
no ROS, simulator, camera or gripper interface. Local execution is separate from
a hosted run after an approved push.

## Platform reproduction

[Recorded versions](recorded_environments.json) are observations, not a unified
historical lockfile. Original simulation used Isaac Sim 5.1/Python 3.11; the
physical stack used Ubuntu 20.04.6, Python 3.8.10 and ROS1 Noetic. The portable
Python 3.10+ package does not claim installation compatibility with that older
ROS runtime. Preserve historical runtimes separately for identical-run studies.

For simulation, obtain legitimate UR10/gripper/workcell assets, then configure
USD/prim paths, RGB-D registration, intrinsics, camera axes, joints, achieved-state
settling, dataset manifests and family-specific budgets. Inspect platform-owning
scripts before invocation, including `--help`: some initialise Isaac on import.
Several retained helper scripts still refer to original experiment data paths
and generic `Path.home() / "thesis_ws"`. Complete raw campaign and scene assets
are not bundled. These are limitations of historical entry points; the final
frozen AST loader avoids their top-level platform imports.

For physical reproduction, supply ROS/PyKDL, Azure Kinect SDK/pyk4a, PySerial,
models/controllers, transforms and a commissioned workcell. Source entry points
are mapped in [architecture](architecture.md). Inspect preflight before positioning
or grasp execution. Validate transforms, joint order, IK, depth/association,
geometry, limits, settling and completion on the actual cell. Preserved historical
operator approval fields are not approval for a new experiment.

The [execution-status map](architecture.md#execution-status) distinguishes final
experiment sources from historical/internal utilities whose source dependencies
are incomplete. Those utilities are retained for context or regression helpers;
they are not independently executable public applications.

| Local contract | Meaning |
| --- | --- |
| `THESIS_EXTERNAL_WORKSPACE` | Root above `catkin_ws/src` for separately obtained platform/model material; default relative `external_dependencies` |
| `THESIS_ROBOT_HOST` | Authorised host checked by green-grasp configuration; not a universal ROS/controller setting |
| `THESIS_GRIPPER_DEVICE` | Serial device for commissioning and green-grasp consistency checks; match local task JSON |
| `robot_safety.host`, `gripper.serial_device` in task JSON | Replace placeholders in an ignored local copy with commissioned endpoints |
| ROS environment/topics, home pose, URDF/meshes and launch files | Obtain and verify separately; not bundled |

Keep local copies in ignored `local_configuration/` and external dependencies in
ignored `external_dependencies/`. Use the actual runner's options. Save new runs
separately from evidence. Precision positioning precedes separately planned,
monitored descent/closure/lift; no continuous visual contact control is claimed.
