# Physical UR10 research

The physical implementation includes registered RGB-D acquisition, segmentation
and association, C2/C4 features, depth-quality handling, reconstructed task
geometry, PyKDL mapping, bounded trajectories, precision acceptance and a separate
Robotiq descent/closure/lift sequence.

| Responsibility | Implementation |
| --- | --- |
| Target association and camera mapping | [adapters/](../phase3_real_robot/adapters/) |
| Frozen policy and observation/execution supervision | [hybrid/](../phase3_real_robot/hybrid/) |
| Frozen-source preflight | [preflight_real_frozen_A6_A7_A8.py](../phase3_real_robot/scripts/hybrid/preflight_real_frozen_A6_A7_A8.py) |
| Positioning runner | [run_real_frozen_A6_A7_A8.py](../phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py) |
| Descent, contact and lift | [grasp/](../phase3_real_robot/grasp/) |
| Blue/green/red grasp entry points | [scripts/grasp/](../phase3_real_robot/scripts/grasp/) |
| Empirical mounting and task settings | [config/](../phase3_real_robot/config/) |

Nine selected successful executions span three geometries. See
[implementation and sensing adaptations](../docs/real_robot_implementation.md),
[original photographic sequences](../media/README.md) and
[quantitative results](../results/summary.md). These demonstrate physical
feasibility; they do not estimate an unbiased physical success probability.

The measured-depth limitation and red-object tabletop reconstruction are retained
as substantive research. Inferred top geometry is not relabelled as measured
object depth. Physical contact motion is geometrically planned after visual
positioning. Platform assets/controllers and an independently commissioned cell
are required to run the hardware entry points; see
[reproduction](../docs/reproduction_guide.md).
