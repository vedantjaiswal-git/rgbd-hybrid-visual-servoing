# Environments and installation

Use separate environments for offline analysis, Isaac simulation and physical
robot integration. [recorded_environments.json](recorded_environments.json)
records observed versions, not a unified historical lockfile.

## Portable analysis (Python 3.10+)

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` in Bash. If PowerShell activation is disabled, invoke
`.venv\Scripts\python.exe` directly; no execution-policy change is necessary.

```bash
python -m pip install -e .
python scripts/check_environment.py
python scripts/reproduce_results.py
python -m unittest discover -s tests -v
python scripts/validate_release.py
```

An editable source-tree installation is supported: original script paths, source
manifests and relative data references remain meaningful. Do not use an installed
wheel as a self-contained simulator/robot application. Table reproduction and
static checks also run without installation using only the Python standard
library. NumPy enables numerical tests. Add image processing if needed:

```bash
python -m pip install -e ".[image]"
```

`requirements-offline.txt` lists portable runtime ranges. It is not a historical
experiment lock. Do not install both OpenCV GUI and headless distributions into
the same environment. An unavailable image/platform dependency must be reported
as unavailable, not as a successful integration test.

## Recorded execution stacks

| Use | Recorded stack | Additional prerequisites |
| --- | --- | --- |
| Offline portfolio validation | Python 3.12.14; NumPy 2.3.5 | OpenCV optional; no hardware interfaces |
| Simulation | Isaac Sim 5.1; Python 3.11 | Compatible GPU/driver, scene, robot/gripper assets and calibrated camera configuration |
| Original UR10 experiments | Ubuntu 20.04.6; Python 3.8.10; ROS1 Noetic | PyKDL, Azure Kinect SDK/pyk4a, installed controllers, transforms and commissioned cell |

The current portable package requires Python 3.10+; that is not a claim that the
historical ROS Python 3.8 environment can install this package unchanged. Keep the
archived experiment runtime separate when reproducing those historical runs.
The version-specific [Isaac 5.1 installation guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
uses Python 3.11. A new runtime version is a new reproduction environment, not
evidence of an identical rerun.

Detailed platform contracts and reproduction limits are in the
[reproduction guide](../docs/reproduction_guide.md).
