#!/usr/bin/env python3
"""Explicit manual gripper commands; no robot-arm interface or automatic release."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from rgbd_servoing.robot.grasp.blue_p0_sequence import require
from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper


def operate(operation, gripper, cfg, log):
    if operation == 'status':
        return gripper.read_status()  # Report actual faults; never activate to inspect.
    if operation == 'activate':
        return gripper.activate(log)  # Already active: no reset, opening or release.
    # Every CLI invocation opens a new serial connection. Settle its startup
    # status before any movement; never activate/reset as part of this wait.
    try:
        status = gripper.read_initial_status()
    finally:
        for sample in gripper.initial_status_samples:
            log('GRIPPER_STARTUP_STATUS',status=sample)
    gripper.healthy(status)
    if operation in ('open', 'close'):
        return gripper.move_position(0 if operation == 'open' else 255, cfg, log)
    require(operation == 'hold', 'Unknown gripper operation')
    require(status['gGTO'] == 1 and status['gOBJ'] in (2, 3), 'Hold requires a stopped commanded state')
    return status  # Hold never writes a new target, reset or activation bit.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('status', 'open', 'close', 'hold', 'activate'))
    parser.add_argument('--measurements', type=Path,
                        default=ROOT/'src/rgbd_servoing/robot/config/blue_p0_grasp_measurements.json')
    parser.add_argument('--device', help='Explicit serial-device override')
    args = parser.parse_args()
    cfg = json.loads(args.measurements.read_text())
    if args.device:
        cfg['gripper']['serial_device'] = args.device
    def log(event, **data):
        print(json.dumps(dict(event=event, **data)), flush=True)
    gripper = None
    try:
        RtuGripper.require_unowned(cfg['gripper']['serial_device'])
        gripper = RtuGripper(cfg['gripper'], allow_writes=args.operation in ('open', 'close', 'activate'))
        status = operate(args.operation, gripper, cfg, log)
        log('RESULT', operation=args.operation, status=status, robot_arm_commanded=False)
        if args.operation == 'hold':
            print('Retaining current command; Ctrl-C disconnects without opening/resetting.', flush=True)
            while True:
                time.sleep(.2)
                current = gripper.read_status()
                gripper.check_unchanged(current, status)
        return 0
    except KeyboardInterrupt:
        log('MONITOR_STOPPED', release_commanded=False, reset_commanded=False)
        return 0
    except Exception as exc:
        log('FAILED', error=str(exc), status=gripper.last_status if gripper else None)
        return 2
    finally:
        if gripper is not None:
            gripper.disconnect()


if __name__ == '__main__':
    raise SystemExit(main())
