# Attribution and third-party terms

Authored software uses [MIT](LICENSE); authored research content uses
[CC BY 4.0](LICENSE-CONTENT.md). These grants do not relicense third-party material.

## Robotiq protocol adaptation and project implementation

`src/rgbd_servoing/robot/grasp/robotiq_rtu.py` records register-address and byte-layout
reuse from installed `comModbusRtu` / `baseCModel` sources. This is acknowledged
source-informed reuse, not a claim of clean-room development. The corresponding
public upstream files were inspected at the fixed repository revision
`bd58bce597bc0e186a731ee2932648806cb8a230`:

- [baseCModel.py](https://github.com/ros-industrial-attic/robotiq/blob/bd58bce597bc0e186a731ee2932648806cb8a230/robotiq_c_model_control/src/robotiq_c_model_control/baseCModel.py)
- [comModbusRtu.py](https://github.com/ros-industrial-attic/robotiq/blob/bd58bce597bc0e186a731ee2932648806cb8a230/robotiq_modbus_rtu/src/robotiq_modbus_rtu/comModbusRtu.py)

Both carry **Copyright (c) 2012, Robotiq, Inc.**, with BSD-3-Clause terms.
`comModbusRtu.py` also credits the earlier comModbusTcp adaptation by Kelsey
Hawkins at Georgia Tech. The complete applicable upstream copyright, conditions
and disclaimer are preserved in
[LICENSES/Robotiq-BSD-3-Clause.txt](LICENSES/Robotiq-BSD-3-Clause.txt).

| Included material | Relationship supported by the inspection |
| --- | --- |
| `robotiq_rtu.py`: `decode_status`, `_write`, `read_status` and commissioning `command` | Reproduce the Robotiq command/status layout: activation/go-to bits, position/speed/force bytes, status fields, unit 9 and registers 0x03E8/0x07D0. Treat the documented adaptation as attributed Robotiq-derived protocol material; it is not an original protocol contribution. |
| `robotiq_rtu.py`: serial framing, CRC checking, bounded exchanges, locks, startup settling, monitoring and contact/lift supervision | Project implementation using PySerial and local guards, rather than upstream's ROS-message classes and PyModbus client. These implementations are absent from the two inspected upstream files. This comparison supports, but does not independently prove, their project authorship; conventional Modbus CRC logic is not claimed as a novel research contribution. |
| `src/rgbd_servoing/robot/scripts/diagnostics/commission_gripper.py`: `initialize`, `move_empty` | The historical record credits the installed RST `CModelGripperActionServer::issueActivation()` reset/wait/activate procedure and `CModelSimpleController` open/close conventions. The Python wrapper, logging and bounded monitoring are project implementation; the procedure is borrowed behaviour, not a new algorithm. No RST action-server or SimpleController source is distributed here. |
| `src/rgbd_servoing/robot/scripts/grasp/control_gripper.py` and the grasp/UR10 integration | Project orchestration calling the adapter; not copies of the inspected upstream ROS driver classes. |

The author's additions remain MIT-licensed. Robotiq-derived material retains the
BSD-3-Clause terms; it is not relabelled as exclusively author-owned MIT code.
Redistributors must retain the applicable MIT notice and Robotiq copyright,
conditions and disclaimer. Binary distributions must reproduce the BSD notice
in accompanying documentation/materials. Neither Robotiq nor its contributors
may be used to endorse a derived product without permission.

### Historical installation: explicitly unverified

The private recovery's `Reproducibility/DEPENDENCY_REVISIONS.json` records the
institute UR10 repository at `f70066a0ff37d34f2380d4e8f7439485d09b89e6`.
Its `Withheld/SANITISED_SOURCE_INVENTORY.csv` and the main recovery's
`08_Verification/WITHHELD_SOURCE_ITEMS.csv` list both installed Python files in a
separate `withheld_sources.tar`. That container was not found in the available
archive or targeted local recovery locations. The inventories provide no
per-file hashes or installed package version. Their generic institutional
ownership caution is not proof of an additional licence restriction on the
public adapter.

The following hashes identify **public upstream files only**. Retrieved bytes
were checked against the upstream Git blob identities before SHA-256 calculation.
They are not installed-file hashes or an asserted historical package version.

| Upstream component at the revision above | SHA-256 |
| --- | --- |
| `baseCModel.py` | `71ee0e1d88ad5e3bff22e5c53ea9e7828d3c051bebf232b33977ecd5ce25390e` |
| `comModbusRtu.py` | `230cff25989001ed12300da14b1c31f58c414ea1af3a3715e4de5676cceca854` |

No exact installed-file identity, unchanged-upstream installation, installed
licence header or absence of local modifications is certified. The installed
package and withheld container remain outside this distribution. Do not later
add their source or undocumented local adaptations under this notice without
checking their actual contents and rights. See the scoped
[publication decision](docs/publication.md#robotiq-publication-decision).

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
[publication scope](docs/publication.md) and
[scientific references](docs/references.md).
