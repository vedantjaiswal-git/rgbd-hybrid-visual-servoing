# Test scope

Run the portable suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

| Tests | Inputs / dependencies | Meaning |
| --- | --- | --- |
| `test_offline_reproduction.py` | Standard-library CSV/JSON analysis | Frozen populations, numerical routing and reported outcome definitions |
| `test_numerical_helpers.py` | NumPy; OpenCV for one integration import | Retained geometric goal and original damped-SVD numerical behaviour |
| `test_release_integrity.py` | Standard library; NumPy/OpenCV for optional loader check | Full table agreement, manifest portability and sample validity |

Synthetic numerical fixtures are test inputs, not experimental evidence. The
damped-inverse test compiles the retained function's AST in isolation and does
not claim to have imported its OpenCV-dependent module.

The original tests under `phase3_real_robot/hybrid/tests/` are retained for
research inspection. Most require OpenCV plus historical run folders, goals,
private home/model configuration or archived endpoint fixtures that are not part
of this compact release. Do not run blanket discovery there expecting a complete
portable suite, or replace missing real evidence with invented fixtures.
`historical/jacobian17/` has its own restoration and dependency requirements.

This suite does not execute Isaac, import live ROS nodes, open a camera/serial
device, or command hardware. Report skips and platform coverage separately.

## Historical baseline and CI

The recorded preparation baseline on 22 December 2026 was **29 passed and one
OpenCV-dependent test skipped**, using Python 3.12.14 with NumPy 2.3.5. This is
retained historical evidence, not an assertion about a new local or hosted run.

[Portable CI](../.github/workflows/portable-research.yml) is configured for Python
3.10 and 3.12 on Linux, installing the project plus headless OpenCV. It runs only
the top-level portable suite, offline table reproduction and release validation.
No lab-only regression, ROS node, simulator, camera or gripper is started.
Hosted runs are unverified until the workflow executes after an approved push.
