# Simulation research

The implementation retains the frozen A1–A8 comparisons and the conditional
A6→A8 generalisation policy, with original namespaces and source identities.

![Isaac research workcell](../media/simulation/workcell.png)

Original workcell screenshot; underlying NVIDIA/vendor assets retain their terms.

| Study / responsibility | Source entry point |
| --- | --- |
| Comparative benchmark definitions, metrics and wrappers | [ibvs/benchmark_phase1](../ibvs/benchmark_phase1/) |
| Cube A6 geometric supervisor | [run_phase1_A6_dataset_A_v13_d4_supervisor.py](../ibvs/dataset_A_v2/scripts/run_phase1_A6_dataset_A_v13_d4_supervisor.py) |
| Cuboid geometric supervisor | [v13_candidate_supervisor.py](../ibvs/dataset_B_fixed_cuboid/scripts/utils/v13_candidate_supervisor.py) |
| Frozen Phase 2 routing | [phase2_policy_v1.py](../ibvs/phase2_same_class_generalization/scripts/phase2_policy_v1.py) |
| Phase 2 live simulation pipeline | [run_phase2_continuous_live_pipeline_v1.py](../ibvs/phase2_same_class_generalization/scripts/run_phase2_continuous_live_pipeline_v1.py) |
| Simulated RGB-D perception | [extract_top_surface_features_rgbd_finalised_sim.py](../isaac/scripts/extract_top_surface_features_rgbd_finalised_sim.py) |
| Portable statistics | [reproduce_results.py](../scripts/reproduce_results.py) |

Read [architectures and budgets](../docs/simulation_implementation.md),
[methodology](../docs/methodology.md), [evaluation](../docs/experimental_evaluation.md)
and the [results summary](../results/summary.md). Fresh simulator execution requires
separate assets and configuration; review startup code before invoking a runner.
