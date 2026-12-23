#!/usr/bin/env python3
"""Internal camera-only JSONL worker; no ROS or motion imports."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from rgbd_servoing.robot.hybrid.persistent_kinect import PersistentKinect


def main():
    camera = PersistentKinect()
    try:
        for line in sys.stdin:
            request = json.loads(line)
            reply = {}
            try:
                if request['operation'] == 'capture':
                    reply['metadata'] = camera.capture_to(request['output'], request['timeout_s'])
                elif request['operation'] == 'close':
                    camera.close()
                else:
                    raise ValueError('Unknown camera-only worker operation')
            except BaseException as exc:
                reply['error'] = f'{type(exc).__name__}: {exc}'
            reply['stats'] = camera.stats.copy()
            print('__KINECT_REPLY__'+json.dumps(reply), flush=True)
            if 'error' in reply or request['operation'] == 'close':
                break
    finally:
        camera.close()


if __name__ == '__main__':
    main()
