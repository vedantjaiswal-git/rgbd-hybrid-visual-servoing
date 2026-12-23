#!/usr/bin/env python3
"""Red HOME-to-grasp runner; offline by default, physical confirmation required."""
import argparse
import _thread
import copy
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from rgbd_servoing.robot.grasp.blue_p0_sequence import Journal, require, run_sequence, source
from rgbd_servoing.robot.grasp.red_p0_sequence import (
    BASELINE, GOAL, PROFILE, CONFIRMATIONS, RedHardware, configuration_errors,
    positioning_command, positioning_configuration, validate_precision,
    surface_fit_policy,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('offline', 'execute-autonomous'), default='offline')
    parser.add_argument('--run-pregrasp', action='store_true')
    parser.add_argument('--red-workspace-reference', action='store_true',
        help='Use measured-workbench + known 40 mm top geometry for red positioning and grasp; requires flat placement and verified height')
    parser.add_argument('--measurements', type=Path, default=ROOT/'src/rgbd_servoing/robot/config/red_p0_grasp_measurements.json')
    parser.add_argument('--output', type=Path, required=True, help='NEW directory, never overwritten')
    parser.add_argument('--video-evidence', type=Path)
    parser.add_argument('--confirm-red-physical-setup', action='store_true',
        help='Operator confirms EE -Y jaw axis across 50 mm, both fingers, unchanged mounting, optical offset, table/path clearance and 20 mm engagement; workspace fallback additionally requires red flat on the verified bench with 40 mm height')
    args = parser.parse_args()
    execute = args.mode == 'execute-autonomous'
    if execute and not args.run_pregrasp:
        parser.error('Full red execution requires --run-pregrasp from HOME')
    journal = Journal(args.output)
    hw = gripper = None
    try:
        cfg = copy.deepcopy(json.loads(args.measurements.read_text()))
        if args.red_workspace_reference:
            cfg['surface_estimation'] = 'workspace-table'
            cfg['workspace_physical_setup_confirmed'] = bool(args.confirm_red_physical_setup)
        require(args.red_workspace_reference == (cfg.get('surface_estimation') == 'workspace-table'),
                'Workspace fallback requires the explicit matching launch flag')
        if args.confirm_red_physical_setup:
            cfg['operator_confirmations'] = dict.fromkeys(CONFIRMATIONS, True)
            cfg['operator_verified_vertical_finger_table_clearance'] = True
            cfg['physical_confirmation_source'] = 'Operator explicitly supplied --confirm-red-physical-setup at launch'
        journal.save('measurements_input.json', cfg)
        policy = surface_fit_policy(cfg)
        metadata = json.loads((journal.folder/'run_metadata.json').read_text())
        metadata['surface_fit_policy'] = policy
        journal.save('run_metadata.json', metadata)
        journal.save('operator_confirmation.json', dict(
            explicit_launch_flag=args.confirm_red_physical_setup,
            confirmations=cfg.get('operator_confirmations', {}), wall_time=time.time()))
        positioning_configuration(workspace_reference=args.red_workspace_reference)
        journal.save('implementation_provenance.json', dict(
            surface_fit_policy=policy,
            head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            baseline=source(BASELINE/'run_config.json'), goal=source(GOAL), profile=source(PROFILE),
            sources=[source(p) for p in sorted((ROOT/'src/rgbd_servoing/robot/grasp').glob('*.py'))]+[source(__file__)],
            measurements=source(args.measurements), physical_tcp_calibrated=False))
        (journal.folder/'working_tree_status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
        (journal.folder/'tracked_working_tree.patch').write_text(subprocess.check_output(['git','diff','--binary'],cwd=ROOT,text=True))
        errors = configuration_errors(cfg)
        journal.save('missing_measurements.json', errors)
        if not execute:
            journal.save('result.json', dict(classification='OFFLINE_CONFIGURATION_CHECK', hardware_access=False,
                surface_fit_policy=policy,
                configuration_ready=not errors, blockers=errors,
                positioning_command=positioning_command(journal.folder/'precision_pregrasp',
                    workspace_reference=args.red_workspace_reference)))
            return 0
        require(args.confirm_red_physical_setup, 'Explicit --confirm-red-physical-setup required before hardware access')
        require(not errors, 'Red prerequisites missing: '+', '.join(errors))
        from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper
        hw = RedHardware(journal, cfg)
        hw.verify_gripper_ownership()
        RtuGripper.require_unowned(cfg['gripper']['serial_device'])
        gripper = RtuGripper(cfg['gripper'], allow_writes=True)
        hw.verify_at(hw.io.home)
        gripper.prepare_for_pregrasp(cfg, journal)
        gripper.start_monitor(journal.event, _thread.interrupt_main)
        def terminate(signum, frame):
            raise KeyboardInterrupt('Signal termination: cancel active motion and verify stop')
        signal.signal(signal.SIGTERM, terminate)
        result = run_sequence(hw, gripper, cfg, journal,
            lambda plan,h,g:h.authorize_from_launch(plan,g), execute=True, precision_validator=validate_precision)
        print(json.dumps(result, indent=2), flush=True)
        if result.get('lift_motion_completed'):
            print('Lift finished. Holding object; Ctrl-C stops monitoring without release.', flush=True)
            target = json.loads((journal.folder/'complete_plan.json').read_text())['lift']['q_end']
            try:
                while True:
                    hw.verify_at(target)
                    gripper.check_holding(gripper.read_status(), cfg)
                    time.sleep(.1)
            except BaseException as exc:
                fault = gripper.monitor_error or (None if isinstance(exc, KeyboardInterrupt) else str(exc))
                journal.save('hold_monitor_result.json', dict(error=fault,reason=str(exc),
                    release_commanded=False,reset_commanded=False,return_home_commanded=False))
                if fault: print('Hold monitor stopped on fault: '+fault, file=sys.stderr)
                return 2 if fault else 0
        return 2
    except BaseException as exc:
        # Never overwrite a durable sequence outcome with a preparation error.
        if not (journal.folder/'result.json').exists():
            journal.save('result.json', dict(classification='NOT_READY_OR_INTERRUPTED', error=f'{type(exc).__name__}: {exc}'))
        print(f'NOT READY: {exc}', file=sys.stderr)
        return 2
    finally:
        journal.save('video_evidence.json', dict(external_path=str(args.video_evidence) if args.video_evidence else None,
            file_present=bool(args.video_evidence and args.video_evidence.is_file()),
            object_visibly_lifted=None,review_required=True,recording_started_by_runner=False))
        try:
            if gripper is not None: gripper.disconnect()
        finally:
            if hw is not None: hw.close()


if __name__ == '__main__':
    raise SystemExit(main())
