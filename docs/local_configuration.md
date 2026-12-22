# Local platform configuration

Portable statistics and top-level tests need no robot endpoints, SDKs or private
configuration. Platform runners retain explicit hardware/asset prerequisites.
The [recorded research configurations](../phase3_real_robot/config/) preserve
empirical geometry and protocol history; historical operator authorisation in
them is not authorisation to run a new experiment.

| Contract | Meaning |
| --- | --- |
| `THESIS_EXTERNAL_WORKSPACE` | Root above `catkin_ws/src` for separately obtained platform/model sources; default is relative `external_dependencies` |
| `THESIS_ROBOT_HOST` | Authorised host used by the green-grasp configuration consistency check; not a universal replacement for every ROS/controller setting |
| `THESIS_GRIPPER_DEVICE` | Actual serial device for explicit commissioning and the green-grasp device consistency check; set the matching device in local task JSON |
| `robot_safety.host` in task JSON | Replace the placeholder in a local configuration copy with the commissioned controller's host |
| `gripper.serial_device` in task JSON | Supply the actual local serial device; no laboratory device serial identifier is distributed |
| ROS environment and controller topics | Configure in the ROS workspace and selected runner; no private ROS master is supplied |
| Home pose, URDF, meshes, controller/launch files | Obtain and validate on the commissioned system; not bundled |

Store machine-specific copies in ignored `local_configuration/` and external
platform dependencies in ignored `external_dependencies/`. Pass their paths via
the actual runner's configuration options after inspecting that runner. Setting
one environment variable does not certify all platform dependencies.

Several legacy simulator scripts retain experiment-specific data paths, and the
one-shot initializer still uses a generic `Path.home() / "thesis_ws"` convention.
These are documented historical entry points, not portable ready-to-run examples.
Adapt path/configuration handling in a separately recorded reproduction branch;
keep frozen algorithm formulas and evidence separate from infrastructure edits.
