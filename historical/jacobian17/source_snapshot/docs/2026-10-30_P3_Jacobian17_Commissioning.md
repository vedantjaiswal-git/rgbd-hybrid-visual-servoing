# P3 Jacobian-17: bounded commissioning procedure

Status: offline implementation validated. The operator subsequently reported all physical checks complete and explicitly authorized full autonomous HOME-start execution with the experimental 17 profile. This is operator-reported verification; the coding agent did not inspect the live robot or independently verify physical clearance/dynamics.
Branch: `experimental-p3-jacobian17-commissioning`, based on `7ae82b5`.
Baseline profile/default remains `commissioned-15`; `phase3-real-robot` reference is unchanged.
The experimental profile changes only the robot conditioning limit to 17, including current/recovered observations and all 41 trajectory samples. Rank 6 and joint, depth, projection, timing, tracking, freshness, settling and stopping guards remain active. Original A6/Pareto selection and A8_D4 code are unchanged. V2 and the abandoned candidate filter are forbidden.

## Before any physical target

1. Obtain operator/supervisor approval for this explicit experimental profile. Review continuous-path and joint/model uncertainty bounds, full arm/tool/camera/cable clearance, installed payload/centre of mass and dynamic limits. Finite offline samples do not establish these facts. Preserve all experimental records.
2. Independently verify the actual named joint state, stationary robot, correct controller ownership and exclusive command channels. Perform separately supervised HOME recovery if necessary; require HOME error <=0.001 rad. No automatic recovery or endpoint replay is provided.
3. Run the documented live preflight using `--jacobian-guard-profile experimental-17`, only when the operator has authorized live inspection. It does not authorize execution. This preparation task did not run live preflight, ROS, capture or motion.
4. Make a fresh original-HSV shadow with the established run009 configuration:

```bash
cd ~/thesis_ws
source ~/catkin_ws/devel/setup.bash
source thesis_evaluation/2026-10-29_ur10_projection_live_readiness/run009_arguments.sh
python3 -B phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py \
  "${UR10_RUN009_ARGS[@]}" \
  --jacobian-guard-profile experimental-17 \
  --mode shadow --max-physical-targets 1 --validation-projection batched \
  --output data/phase3_2026-10-30/2026-10-30_P3_up_blue_D4_jacobian17_commissioning_shadow01
```

Use a new suffix if that output exists. Verify correct target association and effective D4 mask, HOME/stationarity, all saved physical guards, explicit profile/limit provenance, and `command_published=false`. Review the exact full physical path independently of image projection.

5. The operator has explicitly authorized autonomous execution. Existing execution modes now apply to the 17 profile: `--mode execute --max-physical-targets 1` retains one interactive target; `--mode execute --autonomous-execute --max-physical-targets 0` permits continuous guarded execution under the frozen stage horizons. The latter sends commands without per-target prompts. HOME, original HSV, matrix/rank verification, all 41 path samples, joint/depth/projection/tracking/freshness/settling/stopping guards remain active. A fresh run recaptures/recomputes; a saved shadow is never replayed. Keep emergency stop accessible.
6. Require verified target/stationarity (<=0.001 rad error and <=0.001 rad/s), inspect tracking feedback and any controller faults, and preserve post-motion perception. The existing path tolerances remain 0.015 rad, elbow 0.020 rad; the existing verified-stop logic remains active. Any unverified stop forbids continuation. A controller `ABORTED/-5` retains its existing separate measured-state/stop verification; it is never rewritten as action-server success. HOME cleanup is a separate supervised operation.

## Scope limit

A one-target HOME run does **not** reach the archived decision_012 configuration or validate operating above condition 15. The original P3 decision_012 reaches 16.161924 and passes the offline 17 profile, but was never physically executed in that archived run. Autonomous execution retains A6 history in one process; endpoint restart remains prohibited. Offline preparation does not establish physical safety or guarantee task completion.

The baseline branch and archived evidence must be preserved. Changes on this branch are uncommitted; archive them before switching back to the baseline. The earlier offline-only diagnostic intentionally requires byte-identical baseline sources; use `test_jacobian17_commissioning.CommissioningProfileTests` for the integrated variant's archived regression.
