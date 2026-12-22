# System architecture and source map

Original namespaces are preserved. Navigation directories do not duplicate working algorithms.

| Responsibility | Actual source |
| --- | --- |
| Moments / orientation | `ibvs/dataset_A_v2/scripts/utils/moment_visual_features.py` |
| C4 derivative | `ibvs/dataset_A_v2/scripts/utils/d4_edge_moment_ibvs.py` |
| Analytical goals | `ibvs/dataset_A_v2/scripts/utils/geometry_adaptive_visual_goal.py` |
| Interaction matrix / feedback | `analytical_moment_interaction_matrix.py`, `moment_ibvs_controller.py` in that utils directory |
| Named geometric/supervisory source | `phase3_real_robot/hybrid/frozen_source.py` source table |
| Reused policy | `phase3_real_robot/hybrid/frozen_policy.py` |
| Physical association | `phase3_real_robot/adapters/perception/real_target_association.py` |
| Observations / runtime | `phase3_real_robot/hybrid/real_io.py`, `runtime_profiles.py` |
| Kinematics / transforms | `real_kinematics.py`; robot and transform adapters |
| Trajectory / logging | `phase3_real_robot/hybrid/trajectory.py`, `terminal_logging.py` |
| Grasp / contact / lift | `phase3_real_robot/grasp/` |

`frozen_source.py` compiles selected original AST function bodies/helpers with explicit dependency and I/O injection, instead of importing simulator-owning scripts. This is source reuse, not a claim that every development script is a portable library.

```mermaid
flowchart TD
    T["Task and mounting geometry"] --> G["Goal and visual feature helpers"]
    S["Simulator observations"] --> P["Perception and reconstructed geometry"]
    H["Physical RGB-D and measured joints"] --> P
    G --> C["Frozen positioning policy"]
    P --> C
    C --> V{"Admissible correction?"}
    V -->|simulation| I["Isaac execution adapter"]
    V -->|physical| K["PyKDL and bounded trajectory"]
    V -->|stop| E["Accepted or classified endpoint"]
    I --> S
    K --> H
```

Robot models, installed controller/launch packages and simulator scenes remain
separate platform dependencies. See [configuration](local_configuration.md) and
[reproduction](reproduction_guide.md) for the interface contract. This separation
does not remove the authored perception, kinematics or control implementation.
