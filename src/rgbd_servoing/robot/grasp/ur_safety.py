"""Passive UR secondary-stream safety flags; never sends bytes to the robot.

Layout follows installed ur_modern_driver robot_state.cpp::unpackRobotMode:
eight timestamp bytes, seven flag bytes. Unrecognized/truncated data fails closed.
"""
import socket
import struct
import threading
import time

from rgbd_servoing.robot.grasp.blue_p0_sequence import require


def robot_mode(frame):
    require(len(frame) >= 5 and struct.unpack('>I', frame[:4])[0] == len(frame), 'Invalid UR frame length')
    if frame[4] != 16:
        return None
    offset = 5
    while offset < len(frame):
        require(offset+5 <= len(frame), 'Truncated UR subpackage')
        length = struct.unpack('>I', frame[offset:offset+4])[0]
        require(length >= 5 and offset+length <= len(frame), 'Invalid UR subpackage length')
        if frame[offset+4] == 0:
            data = frame[offset+5:offset+length]
            require(len(data) >= 15 and all(v in (0, 1) for v in data[8:15]), 'Unknown robot-mode flag layout')
            return dict(timestamp=int.from_bytes(data[:8], 'big'), connected=bool(data[8]),
                        enabled=bool(data[9]), powered=bool(data[10]), emergency_stop=bool(data[11]),
                        protective_stop=bool(data[12]), program_running=bool(data[13]), paused=bool(data[14]))
        offset += length
    return None


def check_safety(status, now):
    require(status is not None and 0 <= now-status['received_monotonic'] <= 1., 'Robot safety feedback missing/stale')
    require(status['connected'] and status['enabled'] and status['powered']
            and not status['emergency_stop'] and not status['protective_stop'] and not status['paused'],
            'Robot disabled, paused, emergency-stopped or protective-stopped')


class SafetyMonitor:
    def __init__(self, host):
        require(host, 'Robot IP for passive safety feedback is missing')
        self.socket = socket.create_connection((host, 30002), timeout=2.)
        self.socket.settimeout(.2)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.status, self.error = None, None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        try:
            deadline = time.monotonic()+2.
            while self.status is None and self.error is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.healthy()
        except BaseException:
            self.close()
            raise

    def _run(self):
        buffered = bytearray()
        previous_timestamp = -1
        try:
            while not self.stop.is_set():
                try:
                    data = self.socket.recv(65536)  # No send/write path exists.
                except socket.timeout:
                    continue
                require(data, 'UR safety stream disconnected')
                buffered.extend(data)
                while len(buffered) >= 4:
                    size = struct.unpack('>I', buffered[:4])[0]
                    require(5 <= size <= 1048576, 'Invalid UR secondary-stream framing')
                    if len(buffered) < size:
                        break
                    frame = bytes(buffered[:size]); del buffered[:size]
                    mode = robot_mode(frame)
                    if mode is not None:
                        require(mode['timestamp'] > previous_timestamp, 'Repeated/backward safety timestamp')
                        previous_timestamp = mode['timestamp']
                        mode['received_monotonic'] = time.monotonic()
                        check_safety(mode, mode['received_monotonic'])  # Latch any observed safety fault; no auto recovery.
                        with self.lock:
                            self.status = mode
        except BaseException as exc:
            with self.lock:
                self.error = str(exc)

    def healthy(self):
        with self.lock:
            status, error = self.status, self.error
        require(error is None, 'Robot safety telemetry failed: '+str(error))
        check_safety(status, time.monotonic())
        return dict(status)

    def close(self):
        self.stop.set()
        self.socket.close()
        self.thread.join(timeout=1.)
