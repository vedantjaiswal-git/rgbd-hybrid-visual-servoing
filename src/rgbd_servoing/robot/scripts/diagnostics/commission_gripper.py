#!/usr/bin/env python3
"""RST-documented gripper-only commissioning; status-only unless explicitly enabled.

Reset/activation matches issueActivation(): zero command, 0.5s, rACT=1,
2.5s activation interval. Open/close use the original SimpleController's rPR
0/255 convention, at reduced register settings (not calibrated physical units).
No ROS server, robot-arm interface, automatic activation or retries are started.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from rgbd_servoing.robot.grasp.blue_p0_sequence import NotReady, require
from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper

DEVICE = __import__('os').environ.get('THESIS_GRIPPER_DEVICE', '')


def command(g, log, *, activate, go=0, position=0, speed=0, force=0):
    require(g.allow_writes, 'Read-only instance cannot commission')
    data = bytes([activate | (go << 3), 0, 0, position, speed, force])
    payload = bytes.fromhex('09 10 03 E8 00 03 06')+data
    log('command', rACT=activate, rGTO=go, rPR=position, rSP=speed, rFR=force)
    response = g._exchange(payload, 8)
    require(response[:6] == bytes.fromhex('09 10 03 E8 00 03'), 'Invalid write acknowledgement')


def wait_status(g, log, predicate, *, timeout=10., minimum_wait=0., activation=False,
                clock=time.monotonic, sleep=time.sleep):
    start = clock()
    while clock()-start < timeout:
        status = g.read_status()
        log('status', **status)
        allowed = (0, 5, 7) if activation else (0,)
        require(status['gFLT'] in allowed, 'Gripper fault '+str(status['gFLT']))
        if not activation:
            g.healthy(status)
            require(status['gOBJ'] not in (1, 2), 'Unexpected contact in empty-workspace functional check')
        if predicate(status) and clock()-start >= minimum_wait:
            return status
        sleep(.1)
    raise NotReady('Commissioning status timeout; no automatic retry')


def initialize(g, log, *, sleep=time.sleep, clock=time.monotonic):
    initial = g.read_status()
    log('initial_status', **initial)
    require(initial['gFLT'] == 0, 'Initial fault must be resolved before activation')
    if initial['gACT'] == 1 and initial['gSTA'] == 3:
        log('already_active')
        return initial
    command(g, log, activate=0)
    sleep(.5)
    command(g, log, activate=1)
    return wait_status(g, log, lambda s:s['gACT'] == 1 and s['gSTA'] == 3 and s['gFLT'] == 0,
                       activation=True, minimum_wait=2.5, sleep=sleep, clock=clock)


def move_empty(g, log, target, speed, force, *, sleep=time.sleep, clock=time.monotonic):
    g.healthy(g.read_status())
    command(g, log, activate=1, go=1, position=target, speed=speed, force=force)
    return wait_status(g, log, lambda s:s['gPR'] == target and s['gGTO'] == 1 and s['gOBJ'] == 3,
                       sleep=sleep, clock=clock)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default=DEVICE)
    p.add_argument('--initialize',action='store_true',help='Explicitly reset/activate; fingers can move')
    p.add_argument('--cycle',action='store_true',help='Explicit clear-workspace open/close/open test; fingers move')
    p.add_argument('--speed-register',type=int,default=30)
    p.add_argument('--force-register',type=int,default=25)
    p.add_argument('--output',type=Path,required=True,help='NEW diagnostic directory')
    args=p.parse_args()
    require(0 <= args.speed_register <= 255 and 0 <= args.force_register <= 255,'Invalid register parameter')
    args.output.mkdir(parents=True,exist_ok=False)
    events=[]
    def log(event,**data):
        row=dict(event=event,unix=time.time(),**data);events.append(row)
        with (args.output/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    result=dict(device=args.device,communication='BLOCKED',activation='NOT VERIFIED',open_close='NOT VERIFIED',
                robot_arm_commanded=False,complete_grasp_launched=False)
    g=None
    try:
        owners=subprocess.run(['fuser',args.device],capture_output=True,text=True)
        require(owners.returncode == 1 and not owners.stdout.strip(),'Port owned or ownership check failed')
        g=RtuGripper({'serial_device':args.device},allow_writes=args.initialize or args.cycle)
        initial=g.read_status();log('read_only_status',**initial)
        result.update(communication='WORKING',initial_status=initial)
        if args.initialize:
            active=initialize(g,log);result.update(activation='VERIFIED',activated_status=active)
        if args.cycle:
            g.healthy(g.read_status())
            result['open_status']=move_empty(g,log,0,args.speed_register,args.force_register)
            result['closed_status']=move_empty(g,log,255,args.speed_register,args.force_register)
            result['final_open_status']=move_empty(g,log,0,args.speed_register,args.force_register)
            result['open_close']='VERIFIED'
    except BaseException as e:
        result['error']=type(e).__name__+': '+str(e)
        if g is not None and g.allow_writes and any(x['event']=='command' for x in events):
            try:
                # Stop only; do not automatically reopen or repeat activation.
                command(g,log,activate=1,go=0,speed=args.speed_register,force=args.force_register)
                result['stop_requested']=True
            except BaseException as se:result['stop_error']=str(se)
    finally:
        if g is not None:g.disconnect()
        with (args.output/'result.json').open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps(result,indent=2))
    return 2 if 'error' in result else 0


if __name__=='__main__':raise SystemExit(main())
