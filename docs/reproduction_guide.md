# Reproduction guide

## Levels of reproduction

| Level | Included inputs | What the command establishes |
| --- | --- | --- |
| Endpoint/table analysis | 794 Phase 1 endpoints, 100 Phase 2 cases, nine physical records | Statistics, routing counts and agreement with reported tables |
| Numerical/helper tests | Retained algorithms and synthetic unit-test inputs | Geometry, damped inversion, evidence integrity and portable source handling |
| Raw observation replay | Representative measured RGB-D samples only | Full campaign replay additionally needs the matching masks, references, intrinsics and raw observations |
| Fresh simulation | Policy, perception, controllers and benchmark source | Requires separately obtained scene/model assets, prim configuration and Isaac runtime |
| Physical experiment | Authored UR10 integration, perception, control and grasping | Requires commissioned hardware, models/controllers, calibration and operator authority |

## Install and run offline

Follow [environment setup](../environment/README.md), then run from the repository root:

```bash
python scripts/check_environment.py
python scripts/reproduce_results.py --output build/reproduced
python -m unittest discover -s tests -v
python scripts/validate_release.py
```

The result script writes JSON, CSV and a readable summary under ignored `build/`.
It compares every Phase 1 mean/median against the submitted Table 5.1 at its
reported precision, and checks Phase 2 geometry counts against Table 5.3.
It retains the last-valid A2 qualifier and keeps manual operational adjudication
separate. The checked-in [results summary](../results/summary.md) is the reader's
entry point; regenerated output is a verification product.

The top-level suite runs without constructing camera, simulator, robot or gripper
interfaces. Numerical tests need NumPy; the integrated feature/control import
needs OpenCV and is explicitly skipped if absent. Retained historical regression
tests in `phase3_real_robot/hybrid/tests/` also reference non-bundled campaign
fixtures and home/model configuration. They remain useful research source, but
are not advertised as a portable passing suite. Their dependency map is in
[tests/README.md](../tests/README.md).

## Fresh simulation

Use an Isaac 5.1/Python 3.11 environment and obtain the legitimate robot, gripper
and workcell assets. The source uses project-relative data paths after portability
edits; these paths do not mean that the complete underlying data/scene is bundled.
Review the actual runner for the selected study in
[simulation/README.md](../simulation/README.md) before invoking it, including
`--help`: simulator-owning scripts can initialise Isaac at module startup.

Configure and verify:

1. Workcell USD, UR10/gripper articulation and object/camera prim paths.
2. RGB/depth registration, intrinsics and optical-axis/depth conventions.
3. Robot joint order, mounting, forward/inverse kinematics and achieved-state settling.
4. Dataset manifests, reference masks, frozen policy and family-specific budgets.
5. A new output directory separated from the preserved measurements.

Validate a single observation and correction before a campaign. Preserve the
documented frozen square derivative and simulation camera-motion approximation
for a historical comparison; record corrected alternatives as new experiments.
No fresh Isaac campaign is claimed by this portfolio validation.

## Physical UR10 integration

The recorded stack is Ubuntu 20.04.6, Python 3.8.10 and ROS1 Noetic; see the
[version record](../environment/recorded_environments.json). ROS/PyKDL, Azure
Kinect SDK/pyk4a, image/numerical libraries and installed UR10/Robotiq controllers
are separate prerequisites. `THESIS_EXTERNAL_WORKSPACE` locates separately
obtained platform material; other environment-variable contracts are documented
in [local configuration](local_configuration.md). A private endpoint or original
robot home-pose file is not supplied.

Review preflight, positioning and grasp runners in
[real_robot/README.md](../real_robot/README.md). Validate transforms, joint order,
IK, depth/association, geometry, motion limits, settling and trajectory completion
on the commissioned cell before motion. Application checks do not replace that
commissioning. Store new observations and configurations separately from the
published evidence. Precision acceptance precedes the separately monitored
descent/closure/lift sequence; no continuous visual contact control is claimed.

Jacobian17 remains an isolated historical experiment. Do not overlay its snapshot
onto the final implementation or count its model-dependent regression as a
portable test result.
