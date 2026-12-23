#!/usr/bin/env python3
"""Blue P0 wrapper: offline by default; execute-autonomous uses launch authorization.

--mode execute-autonomous --run-pregrasp opts into the HOME-start visual run
and complete validated grasp without keyboard prompts. Legacy execute previews
and requests one plan authorization.
No action server/driver is launched. Execute initializes/opens the gripper before pre-grasp.
"""
import argparse
import _thread
import time
import copy
import json
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from rgbd_servoing.robot.grasp.blue_p0_sequence import (  # noqa: E402
    BASELINE, GOAL, Journal, NotReady, configuration_errors, endpoint, prepare_plan, require, run_sequence, source,
)


class OfflineHardware:
    def __init__(self, trial):
        from types import SimpleNamespace
        import numpy as np
        from rgbd_servoing.robot.hybrid.frozen_source import load
        from rgbd_servoing.robot.hybrid.real_kinematics import RealKinematics
        self.summary, self.config, self.path, self.observation = endpoint(trial)
        init = load('initializer', ['matrix_to_quat_wxyz', 'quat_wxyz_to_matrix', 'rotation_error_deg'])
        mount = np.linalg.inv(self.observation['base_T_ee']) @ self.observation['base_T_camera']
        self.kin = RealKinematics((Path(trial)/'observations/robot_description.urdf').read_text(),
                                  SimpleNamespace(initializer=init), mount)

    def pregrasp(self):
        return self.summary, self.config

    def verify_pregrasp_current(self):
        pass  # Archived evidence only; run_sequence forbids using it for actuation.

    def capture_once(self):
        observation = copy.deepcopy(self.observation)
        observation['current_live_capture'] = False
        return observation, self.path.parent

    def prepare(self, observation, folder, cfg):
        return prepare_plan(observation, folder, cfg, self.kin)

    def close(self):
        pass


class UnavailableGripper:
    def read_status(self):
        raise NotReady('OFFLINE: no gripper connection attempted')

    def disconnect(self):
        pass


def missing_inputs(value, prefix=''):
    return configuration_errors(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('offline', 'live-preview', 'execute', 'execute-autonomous', 'gripper-status'), default='offline')
    parser.add_argument('--measurements', type=Path, default=ROOT/'src/rgbd_servoing/robot/config/blue_p0_grasp_measurements.json')
    parser.add_argument('--gripper-device', type=Path, help='Explicit documented serial-device override; never auto-detect or activate')
    parser.add_argument('--output', type=Path, required=True, help='NEW directory; never overwritten')
    parser.add_argument('--replay-trial', type=Path, default=BASELINE, help='Offline only')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--pregrasp-run', type=Path, help='New, still-current accepted precision result')
    choice.add_argument('--run-pregrasp', action='store_true', help='Execute mode only: opt into original P0 visual pipeline')
    parser.add_argument('--preview-only', action='store_true', help='In execute mode stop after preparation; no grasp authorization or motion')
    parser.add_argument('--video-evidence', type=Path, help='External video file/destination; no camera/video process is started')
    args = parser.parse_args()
    execute_mode = args.mode in ('execute','execute-autonomous')
    if args.run_pregrasp and not execute_mode:
        parser.error('--run-pregrasp requires an explicit execution mode')
    journal = Journal(args.output)
    hw, gripper = None, None
    try:
        cfg = json.loads(args.measurements.read_text())
        if args.gripper_device is not None:
            cfg['gripper']['serial_device'] = str(args.gripper_device)
        journal.save('measurements_input.json', cfg)
        journal.save('implementation_provenance.json', dict(
            head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            baseline=source(BASELINE/'run_config.json'), goal=source(GOAL),
            sources=[source(p) for p in sorted((ROOT/'src/rgbd_servoing/robot/grasp').glob('*.py'))]+[source(__file__)],
            measurements=source(args.measurements), video_evidence=str(args.video_evidence) if args.video_evidence else None,
            hardware_experiment_completed=False))
        (journal.folder/'working_tree_status.txt').write_text(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True))
        (journal.folder/'tracked_working_tree.patch').write_text(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT, text=True))
        missing = missing_inputs(cfg)
        journal.save('missing_measurements.json', missing)
        if args.mode == 'gripper-status':
            from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper
            gripper = RtuGripper(cfg['gripper'], allow_writes=False)
            status = gripper.read_initial_status()
            journal.save('read_only_gripper_status.json', status)
            journal.save('gripper_startup_statuses.json', gripper.initial_status_samples)
            print(json.dumps(dict(status=status, actuation_enabled=False)))
            return 0
        if execute_mode:
            require(not missing, 'NOT READY: complete measured/reviewed fields in missing_measurements.json before any motion')
            if args.mode == 'execute':
                require(sys.stdin.isatty(), 'Interactive execute requires a terminal; use execute-autonomous for launch authorization')
        if args.mode == 'offline':
            hw, gripper = OfflineHardware(args.replay_trial), UnavailableGripper()
        else:
            require(args.pregrasp_run is not None or args.run_pregrasp, 'Supply a newly accepted --pregrasp-run; live-preview cannot run/move pre-grasp')
            from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
            from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper
            hw = LiveHardware(journal, cfg, pregrasp_run=args.pregrasp_run, run_pregrasp=args.run_pregrasp)
            hw.verify_gripper_ownership()
            RtuGripper.require_unowned(cfg['gripper']['serial_device'])
            gripper = RtuGripper(cfg['gripper'], allow_writes=execute_mode and not args.preview_only)
            if execute_mode and not args.preview_only:
                if args.run_pregrasp:
                    hw.verify_at(hw.io.home)  # No initialization/opening away from required HOME.
                gripper.prepare_for_pregrasp(cfg,journal)
                gripper.start_monitor(journal.event,_thread.interrupt_main)
            elif execute_mode:
                gripper.check_ready(gripper.read_initial_status(),cfg)  # Preview cannot activate/open.
        execute = execute_mode and not args.preview_only
        if execute:
            def terminate(signum, frame):
                raise KeyboardInterrupt('Signal termination: cancel active motion and verify stop')
            signal.signal(signal.SIGTERM, terminate)
        result = run_sequence(hw, gripper, cfg, journal,
                              lambda plan, h, g: (h.authorize_from_launch(plan,g) if args.mode == 'execute-autonomous'
                                                 else h.authorize(plan,g)), execute=execute)
        print(json.dumps(result, indent=2),flush=True)
        if execute and result.get('lift_motion_completed'):
            print('Lift finished. Retaining closed grasp and lifted pose; Ctrl-C stops monitoring without releasing.',flush=True)
            target = json.loads((journal.folder/'complete_plan.json').read_text())['lift']['q_end']
            try:
                while True:
                    hw.verify_at(target)
                    gripper.check_holding(gripper.read_status(),cfg)
                    time.sleep(.1)
            except BaseException as exc:
                fault = gripper.monitor_error or (None if isinstance(exc,KeyboardInterrupt) else str(exc))
                journal.save('hold_monitor_result.json',dict(error=fault,reason=str(exc),
                    release_commanded=False,reset_commanded=False,return_home_commanded=False))
                if fault:
                    print('Hold monitor stopped on fault: '+fault,file=sys.stderr)
                return 2 if fault else 0
        return 2 if result['classification'] == 'FAILED_OR_INTERRUPTED' else 0
    except BaseException as exc:
        journal.save('result.json', dict(classification='NOT_READY_OR_INTERRUPTED', error=f'{type(exc).__name__}: {exc}',
                                        grasp_executed=False))
        print(f'NOT READY: {exc}', file=sys.stderr)
        return 2
    finally:
        journal.save('video_evidence.json', dict(
            external_path=str(args.video_evidence) if args.video_evidence else None,
            file_present=bool(args.video_evidence and args.video_evidence.is_file()),
            snapshot=source(args.video_evidence) if args.video_evidence and args.video_evidence.is_file() else None,
            object_visibly_lifted=None, review_required=True, recording_started_by_runner=False))
        try:
            if gripper is not None:
                gripper.disconnect()
        finally:
            if hw is not None:
                hw.close()


if __name__ == '__main__':
    raise SystemExit(main())
