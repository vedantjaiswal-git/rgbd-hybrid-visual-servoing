# Research overview

## Motivation and questions

The task is precise visual pre-grasp positioning of stationary cuboids using an eye-in-hand RGB-D camera. Accurate kinematics and predefined trajectories alone cannot compensate for changing observed object/camera geometry. The research asks how geometric and analytical controllers compare, whether a frozen conditional policy handles previously unevaluated dimensions/poses within known cuboid families, and whether this supports physical positioning and grasping under real sensing/execution constraints.

## Integrated workflow

Registered colour/depth and actual joints feed target association, visual features and surface geometry. Known dimensions, mounting and grasp requirements define a fixed reference. Bounded geometric corrections are predicted, qualified and executed with fresh achieved-state feedback. Analytical refinement is admitted conditionally. Acceptance/failure follows the active protocol. Selected physical trials extend accepted positioning with a separate descent, closure/contact and reverse-path lift.

Phase 1 compares A1–A8 on two fixed-geometry datasets of 50 configurations each. Phase 2 evaluates frozen A6→A8 on 100 additional configurations spanning eight known geometries. Physical UR10 work includes perception, reconstruction, kinematics, bounded execution and grasp/contact integration. Nine canonical selected successful grasp-and-lift records span three geometries; they are selected evidence, not an unbiased physical trial census.

| Scope | Material |
| --- | --- |
| Final evaluated method | Geometric A6 with conditional analytical moment A8; geometry-conditioned analytical goal |
| Comparative configurations | Direct corner/moment control, one-shot initialisation, independent endpoint refinements |
| Physical variants | C2/C4 representation, depth-support profiles, red tabletop/known-height fallback |
| Historical experiment | Jacobian17, isolated under `historical/jacobian17` |
| Separate diagnostics | Centroid-hold relaxation and corrected derivative investigations; not frozen evaluation |
| Development history | Learning-related experiments; not the final selected controller/reference |
| Future work | Broader geometry, systematic calibration, disturbed trials and visual feedback during contact |

Some legacy filenames contain “learned”; frozen wrappers reuse selected analytical functions from development scripts. These names do not make the final reference generator or local controller learned. Source provenance identifies included dependencies without importing private Git history.

Sources: submitted thesis Chapters 1, 3–6; defence main slides and technical backups. The submitted thesis and defence take precedence over older development notes for the scientific narrative.
