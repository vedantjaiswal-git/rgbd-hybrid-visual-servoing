# Attribution and third-party terms

Authored software uses [MIT](LICENSE); authored research content uses
[CC BY 4.0](LICENSE-CONTENT.md). These grants do not relicense third-party material.

## Included adaptation

`phase3_real_robot/grasp/robotiq_rtu.py` acknowledges reuse of register addresses and
byte layouts from installed `comModbusRtu` / `baseCModel` sources. Its bounded
Python 3 transport, monitoring and sequence integration are retained as research
implementation. The public upstream
[comModbusRtu.py](https://github.com/ros-industrial-attic/robotiq/blob/kinetic-devel/robotiq_modbus_rtu/src/robotiq_modbus_rtu/comModbusRtu.py)
credits **Copyright (c) 2012, Robotiq, Inc.**, under BSD terms with three conditions,
and notes the earlier comModbusTcp adaptation by Kelsey Hawkins at Georgia Tech.
That complete upstream notice is retained in
[LICENSES/Robotiq-BSD-3-Clause.txt](LICENSES/Robotiq-BSD-3-Clause.txt).

The archived evidence does not establish the exact installed `baseCModel` revision
or all local modifications. Matching that installed file and its notice is the
remaining provenance check for this adaptation; the known upstream notice is not
represented as certification of an unidentified local copy. No installed driver
package is bundled.

## External dependencies

| Dependency | Role | Distribution here |
| --- | --- | --- |
| NumPy; OpenCV | Numerical geometry; segmentation, features and images | Dependencies only |
| SciPy | Platform-specific numerical helpers | Dependency only |
| ROS1 Noetic; PyKDL | Robot communication and kinematics | Not bundled |
| Azure Kinect Sensor SDK; pyk4a | Registered RGB-D acquisition | Not bundled |
| PySerial | Explicit gripper serial transport | Dependency only |
| NVIDIA Isaac Sim and vendor scene assets | Simulation runtime and workcell | Not bundled |

Use each dependency under its supplied terms. Importing or naming a dependency
does not make this repository a redistribution of its installed source or assets.

## Research figures and media

Original thesis diagrams, plots, measurements and photographs are attributed to
Vedant Vinod Jaiswal and retained under the author's selected content licence.
Institute origin alone is not treated as a restriction. Simulator screenshots
depict NVIDIA/vendor assets; the author's licence covers authored contributions,
not those underlying assets. They are rendered research outputs, not bundled
USD/mesh assets or an Isaac runtime. NVIDIA's
[licensing FAQ](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-faq.html)
distinguishes output distribution from runtime redistribution; no specific
prohibition requiring their exclusion was identified. No identifiable
person is visible in the retained experiment photographs reviewed for this release.

Robot models, meshes, full vendor scenes, installed institute driver packages,
private Git history and administrative files are absent. Their absence does not
block publication of independently authored research. See the
[publication scope](docs/publication_and_licensing.md) and
[scientific references](docs/references.md).
