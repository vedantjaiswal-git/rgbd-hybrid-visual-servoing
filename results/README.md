# Experimental results

Start with the [research results summary](summary.md) for all architecture
statistics, generalisation counts and physical UR10 measurements.

| Record | Meaning |
| --- | --- |
| [phase1_endpoints.csv](simulation/phase1_endpoints.csv) | 794 final observations; last-valid endpoint qualifiers retained |
| [thesis_table5_1_reported.csv](simulation/thesis_table5_1_reported.csv) | Independently transcribed rounded Table 5.1 comparison target |
| [phase2_cases.csv](simulation/phase2_cases.csv) | 100 numerical routing records; original contour/raster area semantics retained |
| [phase2_common_raster_endpoints.csv](simulation/phase2_common_raster_endpoints.csv) | Existing common-mask measurements for the 100 final endpoints; agrees with thesis Table 5.2 |
| [thesis_table5_3_reported.csv](simulation/thesis_table5_3_reported.csv) | Reported geometry totals, with separately adjudicated operational counts |
| [reported_outcomes.json](simulation/reported_outcomes.json) | Aggregate written operational outcome and its qualifier |
| [nine_selected_executions.csv](real_robot/nine_selected_executions.csv) | Nine physical runs, action counts, errors and operator/machine qualifiers |
| [figures/](figures/README.md), [media/](../media/README.md) | Original thesis figures and representative observations |

`python scripts/reproduce_results.py` recalculates the statistics into ignored
`build/reproduced/`. This is endpoint analysis, not a fresh simulator/hardware
campaign. Authored results use [CC BY 4.0](../LICENSE-CONTENT.md).
