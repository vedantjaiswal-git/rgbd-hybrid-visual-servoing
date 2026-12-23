# Methodology

## Perception and representation

Registered RGB/depth, colour-supported segmentation and geometric/depth validation define the target support. Physical processing adds target association and geometry-guided completion. The binary support used for features may extend beyond the genuinely measured depth subset; completed pixels do not constitute new sensor measurements.

For binary area `m00` and raster centroid `(ug,vg)`, the moment vector is

$$s=[x_g,y_g,\rho,\theta]^T,\quad x_g=(u_g-c_x)/f_x,\quad y_g=(v_g-c_y)/f_y,\quad \rho=\sqrt{f_xf_y/m_{00}}.$$

Rectangular C2 orientation uses the covariance principal axis modulo π; near-isotropic covariance reduces reliability. Square C4 orientation uses a fourth-order fitted-edge harmonic modulo π/2. Some implementation names say D4; the regulated rotational equivalence is quarter-turn C4. Recomputed fitted corners are geometric features, not individually tracked physical points.

## Analytical task-conditioned reference

Known top dimensions, fixed task orientation, intrinsics and camera mounting generate desired camera poses. A bounded standoff-height search selects the lowest geometrically feasible configuration consistent with corner depth, image margins and footprint size. Projected corners define the raster reference and desired features. Because the camera is offset from the task origin, the target centroid need not equal the principal point. Image-space feasibility does not independently prove reachability or collision clearance.

Implementation: `src/rgbd_servoing/simulation/cube/utils/geometry_adaptive_visual_goal.py`.

## A6: receding geometric positioning

Reconstructed stationary-target geometry predicts appearance after bounded optical translations and optical-Z yaw. Candidate centroid, relative-area and symmetry-aware orientation residuals are checked with visibility, depth and robot feasibility. Hysteretic residual priorities, hold bands, bounded trade-offs and Pareto comparisons qualify selection. One accepted correction executes, then fresh achieved state and observations define the next prediction problem. Frozen cycle/raw-miss handling and classified non-progress remain explicit rather than being replaced by a generic optimiser.

## A8: conditional analytical refinement

The error is current minus desired features, with symmetry-aware angular subtraction. An inverse-depth surface model supplies the reduced moment interaction-matrix terms. Orientation reliability scales the corresponding error and matrix row. Weighted damped inversion computes a correction regulating three optical translations and optical-Z rotation. Admission checks freshness, feature/depth validity, numerical conditioning and robot-state consistency; it does not guarantee convergence.

Native simulation moment convergence requires five consecutive qualifying observations. Terminal acceptance and physical precision have different definitions and must not be merged into that criterion.

## Evaluated limitations remain visible

The frozen square edge derivative has a documented pixel-versus-normalised-coordinate approximation. A corrected derivative is diagnostic and cannot silently replace the evaluated controller. The frozen simulation camera-motion conversion retains its empirical axis mapping and omitted reference-point displacement compensation; physical mapping uses its transform/adjoint relationship. Reported results belong to those actual implementations, not retrospectively corrected versions.

Candidate changes concern portability/infrastructure handling, not numerical control formulas. Original and candidate hashes remain in the provenance inventory. Its frozen-source manifest checks portable derivative bytes, not unmodified originals.

Sources: thesis Chapters 2–3 and Appendix A.1; defence B01–B05.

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
| Separate diagnostics | Centroid-hold relaxation and corrected derivative investigations; not frozen evaluation |
| Development history | Learning-related experiments; not the final selected controller/reference |
| Future work | Broader geometry, systematic calibration, disturbed trials and visual feedback during contact |

Frozen wrappers reuse selected analytical functions from earlier development scripts. The final goal generator and local controller are analytical; earlier learning work is outside the evaluated method. The source inventory records original identities and current package locations.

Sources: submitted thesis Chapters 1, 3–6; defence main slides and technical backups. The submitted thesis and defence take precedence over older development notes for the scientific narrative.
