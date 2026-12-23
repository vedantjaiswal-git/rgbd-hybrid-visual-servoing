# Research data

| Included | Purpose |
| --- | --- |
| [Phase 1 endpoints](../results/simulation/phase1_endpoints.csv) | 794 retained observations for all 16 architecture/family groups |
| [Phase 2 cases](../results/simulation/phase2_cases.csv) | 100 identities, dimensions, numerical routing and terminal measurements |
| [Physical records](../results/real_robot/nine_selected_executions.csv) | Nine selected runs with geometry, action counts and measurement qualifiers |
| [Measured RGB-D samples](README.md) | Genuine green/red camera observations illustrating measured-depth support |
| [Original figures and panels](../media/README.md) | Comparative plots and representative simulation/UR10 observations |

Authored measurements and samples use [CC BY 4.0](../LICENSE-CONTENT.md).
Full raw campaigns, every historical run and administrative records are outside
this compact repository. Their omission limits full replay, not endpoint-table
reproduction. Additional raw-data distribution needs a defined hosting scope;
no public download location is asserted here. Preserve units, measured-versus-
inferred depth, last-valid captures and operator/video qualifiers in derivatives.

## Measured RGB-D support samples

Original approximately viewpoint-matched green and aligned-red RGB/registered measured-depth captures. Depth arrays are uint16 millimetres with zeros for missing samples; no filling/inferred top depth is inserted. The filtered-top coverage values in the thesis use a separate support denominator, not the whole frame. These small samples support inspection; full extraction/replay needs matching support and calibration. Institutional research-data/media clearance remains pending.
