"""Bounded Python-3 Robotiq RTU access, read-only by default; explicit documented startup only.

Register addresses/byte layout reuse installed comModbusRtu/baseCModel sources.
Serial is imported/opened only on explicit construction, never during imports.
"""
from __future__ import annotations

import struct
import threading
import subprocess
import time

from phase3_real_robot.grasp.blue_p0_sequence import NotReady, positive, require


def crc16(payload):
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return struct.pack('<H', crc)


def packet(payload):
    return payload+crc16(payload)


def decode_status(data):
    require(len(data) == 6, 'Malformed gripper status; default zeros are not valid feedback')
    return dict(gACT=data[0] & 1, gGTO=(data[0] >> 3) & 1, gSTA=(data[0] >> 4) & 3,
                gOBJ=(data[0] >> 6) & 3, gFLT=data[2], gPR=data[3], gPO=data[4], gCU=data[5])


class RtuGripper:
    def __init__(self, cfg, *, allow_writes=False, transport=None, clock=time.monotonic, sleep=time.sleep):
        self.clock, self.sleep = clock, sleep
        self.allow_writes = allow_writes
        self.timeout_s = 2.  # Bounded status transactions; no installed unbounded retry loop.
        self.closed_contact = None
        self._transaction_lock = threading.RLock()
        self._monitor_stop = threading.Event()
        self._monitor_thread = None
        self.monitor_error = None
        self.last_status = None
        self.cfg = cfg
        self.command_sent = False
        if transport is None:
            require(cfg.get('serial_device'), 'Actual gripper serial device not identified')
            import serial
            transport = serial.Serial(cfg['serial_device'], 115200, bytesize=8, parity='N', stopbits=1,
                                      timeout=.2, write_timeout=.2, exclusive=True)
        self.transport = transport

    def _read(self, count, deadline):
        data = bytearray()
        while len(data) < count and self.clock() < deadline:
            data.extend(self.transport.read(count-len(data)))
        require(len(data) == count, 'Gripper RTU response timeout/truncation')
        return bytes(data)

    @staticmethod
    def require_unowned(device):
        owners = subprocess.run(['fuser', str(device)], capture_output=True, text=True, timeout=2.)
        require(owners.returncode == 1 and not owners.stdout.strip(),
                'Gripper port owned or ownership check failed; stop the other client first')

    def _exchange(self, payload, length):
        # One status thread and the main motion supervisor share this serial handle.
        with self._transaction_lock:
            return self._exchange_locked(payload, length)

    def _exchange_locked(self, payload, length):
        self.transport.reset_input_buffer()
        request = packet(payload)
        require(self.transport.write(request) == len(request), 'Incomplete gripper RTU request write')
        deadline = self.clock()+self.timeout_s
        reply = self._read(length, deadline)
        require(reply[-2:] == crc16(reply[:-2]), 'Gripper RTU CRC mismatch')
        require(reply[0] == 9 and reply[1] == payload[1], 'Gripper RTU exception/address mismatch')
        return reply

    def read_status(self):
        with self._transaction_lock:
            require(self.monitor_error is None, 'Persistent gripper monitor failed: '+str(self.monitor_error))
            # Function 03 reads status; never writes rACT/rGTO.
            reply = self._exchange(bytes.fromhex('09 03 07 D0 00 03'), 11)
            require(reply[2] == 6, 'Wrong gripper byte count')
            status = dict(decode_status(reply[3:9]), received_monotonic=self.clock())
            self.last_status = status
            return dict(status)

    def read_initial_status(self):
        """Bounded read-only startup settling for the observed bridge fault 9.

        Used only immediately after connecting, before any robot/gripper motion.
        Normal read_status/healthy monitoring still rejects every later fault.
        """
        deadline = self.clock()+2.
        previous = None
        self.initial_status_samples = []
        while self.clock() < deadline:
            status = self.read_status()
            self.initial_status_samples.append(status)
            require(status['gFLT'] in (0, 9), 'Gripper startup fault '+str(status['gFLT']))
            key = tuple(status[k] for k in ('gACT', 'gSTA', 'gOBJ', 'gGTO', 'gPR', 'gPO', 'gFLT'))
            if status['gFLT'] == 0 and key == previous:
                return status
            previous = key if status['gFLT'] == 0 else None
            self.sleep(.1)
        raise NotReady('Gripper communication chip/status did not settle within startup deadline')

    def _write(self, go, speed, force, *, position=255):
        require(self.allow_writes, 'Read-only gripper instance cannot actuate')
        data = bytes([1 | (8 if go else 0), 0, 0, position, speed, force])
        payload = bytes.fromhex('09 10 03 E8 00 03 06')+data
        reply = self._exchange(payload, 8)
        require(reply[:6] == bytes.fromhex('09 10 03 E8 00 03'), 'Gripper write acknowledgement mismatch')

    @staticmethod
    def healthy(status):
        require(status['gACT'] == 1 and status['gSTA'] == 3 and status['gFLT'] == 0,
                'Gripper unhealthy: '+str({k:status.get(k) for k in ('gACT','gSTA','gFLT','gOBJ','gGTO','gPR','gPO')})+'; no automatic recovery during execution')

    def activate(self, log):
        """Explicit startup; reuse the physically commissioned RST reset/activation."""
        require(self.allow_writes, 'Read-only instance cannot activate')
        from phase3_real_robot.scripts.diagnostics.commission_rst_robotiq_gripper import initialize
        initial = self.read_initial_status()
        for status in self.initial_status_samples:
            log('GRIPPER_STARTUP_STATUS', status=status)
        if initial is not None and initial['gOBJ'] in (1, 2):
            self.healthy(initial)  # Never reset an existing active grasp.
            return initial
        status = initialize(self, lambda event, **data: log('GRIPPER_'+event.upper(), **data),
                            sleep=self.sleep, clock=self.clock)
        self.healthy(status)
        return status

    def move_position(self, target, cfg, log):
        """Explicit manual open/close; contact is reported, not treated as a lift."""
        require(self.allow_writes and target in (0, 255), 'Invalid or read-only gripper movement')
        self.healthy(self.read_status())
        c = cfg['gripper']
        deadline = self.clock()+positive(c['closure_timeout_s'], 'gripper motion timeout')
        try:
            self._write(True,c['close_speed_register'],c['close_force_register'],position=target)
            while self.clock() < deadline:
                status = self.read_status(); log('GRIPPER_FEEDBACK',status=status)
                self.healthy(status)
                if status['gPR'] == target and status['gGTO'] == 1:
                    require(target != 0 or status['gOBJ'] not in (1,2), 'Unexpected contact while opening')
                    if status['gOBJ'] == 3 or (target == 255 and status['gOBJ'] == 2):
                        if target == 0:
                            self.check_ready(status,cfg)
                        return status
                self.sleep(.05)
            raise NotReady('Gripper movement timeout')
        except BaseException:
            # Stop this command only; preserve activation and commanded position.
            try:
                self._write(False,c['close_speed_register'],c['close_force_register'],position=target)
                log('GRIPPER_STOP_REQUESTED')
            except BaseException as exc:
                log('GRIPPER_STOP_UNVERIFIED',error=str(exc))
            raise

    def prepare_for_pregrasp(self, cfg, journal):
        self.activate(journal.event)
        status = self.read_status()
        require(status['gOBJ'] not in (1,2), 'Existing contact/grasp: release explicitly with the manual utility first')
        if not (status['gPR'] == 0 and status['gGTO'] == 1 and status['gOBJ'] == 3
                and status['gPO'] == cfg['gripper']['open_feedback_register']):
            status = self.move_position(0,cfg,journal.event)
        self.check_ready(status,cfg)
        journal.save('gripper_preflight_status.json', status)
        journal.save('gripper_startup_statuses.json', self.initial_status_samples)
        return status

    def start_monitor(self, log, on_failure):
        """Read-only polling from before pre-grasp until deliberate shutdown."""
        require(self._monitor_thread is None, 'Gripper monitor already running')
        self.healthy(self.read_status())
        def poll():
            while not self._monitor_stop.wait(.2):
                try:
                    status = self.read_status()
                    log('GRIPPER_PERSISTENT_STATUS',status=status)
                    self.healthy(status)
                except BaseException as exc:
                    if not self._monitor_stop.is_set():
                        self.monitor_error = str(exc)
                        try:
                            log('GRIPPER_MONITOR_FAILED',error=str(exc),status=self.last_status)
                        finally:
                            on_failure()
                    return
        self._monitor_thread = threading.Thread(target=poll,name='robotiq-status',daemon=True)
        self._monitor_thread.start()

    def check_ready(self, status, cfg):
        self.healthy(status)
        c = cfg['gripper']
        require(status['gOBJ'] == 3 and status['gPR'] == 0 and status['gGTO'] == 1
                and status['gPO'] == c['open_feedback_register'],
                'Gripper no longer at the verified 140 mm open state')
        for field in ('close_speed_register', 'close_force_register'):
            value = c[field]
            require(isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 255,
                    'Invalid commissioned '+field)
        positive(c['closure_timeout_s'], 'closure timeout')

    def check_unchanged(self, current, initial):
        self.healthy(current)
        require(all(current[k] == initial[k] for k in ('gACT', 'gSTA', 'gGTO', 'gOBJ', 'gPR', 'gPO')),
                'Gripper changed since the approved initial state')

    def check_holding(self, current, cfg):
        self.healthy(current)
        require(self.closed_contact is not None and current['gOBJ'] == 2 and current['gPR'] == 255,
                'Closing-contact evidence lost; lift/continuation blocked')
        # Keep the settled reference fixed; established profiles default to +1.
        allowance = cfg['gripper'].get('lift_max_closing_change_counts', 1)
        require(type(allowance) is int and 1 <= allowance <= 4,
                'Invalid lift closing-change allowance; expected 1..4 counts')
        require(current['gGTO'] == 1 and 0 <= current['gPO']-self.closed_contact['status']['gPO'] <= allowance,
                'Object/gripper opening changed during lift: post-closure gPO='
                +str(self.closed_contact['status']['gPO'])+', current gPO='+str(current['gPO'])
                +', gGTO='+str(current['gGTO'])+'; allowed closing change 0..'
                +str(allowance)+' counts; no automatic re-baseline')

    def _settle_contact(self, reference, monitor, journal, deadline):
        """Trial08: allow only its observed +3 closing counts before any lift.

        Contact is not independent proof of a secure grasp. Never ratchet the
        reference during lift or interpret these raw counts as millimetres.
        """
        started = self.clock()
        baseline = dict(reference)
        previous = baseline['gPO']
        unchanged_since = started
        stable = 0
        while self.clock() < deadline:
            arm_ready = monitor()  # False pauses confirmation; gripper checks continue.
            status = self.read_status()
            change = status['gPO']-baseline['gPO']
            journal.event('GRIPPER_CONTACT_SETTLING', status=status, initial_contact_position=baseline['gPO'],
                          closing_change_counts=change, allowed_closing_counts=3,
                          elapsed_s=self.clock()-started)
            self.healthy(status)
            require(status['gOBJ'] == 2 and status['gGTO'] == 1 and status['gPR'] == 255,
                    'Contact/closing command lost during post-closure settling')
            require(status['gPO'] >= previous, 'Gripper opening movement during post-closure settling')
            require(0 <= change <= 3, 'Gripper opened or exceeded Trial08 post-contact +3-count allowance')
            if status['gPO'] == previous:
                stable += 1
            else:
                previous = status['gPO']; unchanged_since = self.clock(); stable = 1
            now = self.clock()
            if arm_ready is not False and now < deadline and now-started >= 2. and stable >= 2 and now-unchanged_since >= .2:
                self.closed_contact = dict(status=dict(status), initial_contact_status=baseline,
                    settling_duration_s=now-started, allowed_closing_counts=3,
                    evidence='Settled closing-contact reference; fixed during lift; no metric gap calibration')
                journal.event('GRIPPER_CONTACT_SETTLED', **self.closed_contact)
                return dict(contact_confirmed=True,evidence=self.closed_contact,
                            secure_grasp_independently_verified=False)
            self.sleep(.05)
        raise NotReady('Post-closure contact did not settle within the existing closure timeout')

    def close_authorized(self, cfg, monitor, journal, *, contact_monitor=None):
        require(self.allow_writes, 'Actuation not enabled')
        initial = self.read_status()
        self.check_ready(initial, cfg)
        c = cfg['gripper']
        stable = 0
        deadline = self.clock()+positive(c['closure_timeout_s'], 'closure timeout')
        closure_monitor = monitor if contact_monitor is None else lambda: contact_monitor(deadline)
        self.command_sent = True  # A failed serial write may still have reached hardware.
        try:
            closure_monitor()
            self._write(True, c['close_speed_register'], c['close_force_register'])
            while self.clock() < deadline:
                closure_monitor()
                status = self.read_status()
                self.healthy(status)
                journal.event('GRIPPER_FEEDBACK', status=status)
                require(not (status['gOBJ'] == 3 and status['gPR'] == 255), 'Closed without contact; grasp not confirmed')
                if status['gOBJ'] == 2 and status['gGTO'] == 1 and status['gPR'] == 255:
                    require(c['open_feedback_register'] < status['gPO'] < c['empty_closed_feedback_register'],
                            'Contact feedback at/beyond commissioned empty endpoints')
                    if self.closed_contact is not None and status['gPO'] != self.closed_contact['status']['gPO']:
                        stable = 0
                    self.closed_contact = dict(status=status, evidence='Raw closing-contact feedback; no metric gap calibration claimed')
                    stable += 1
                    if stable >= 2:
                        return self._settle_contact(status,
                            (lambda: contact_monitor(deadline)) if contact_monitor is not None else monitor,
                            journal,deadline)
                else:
                    stable = 0
                    self.closed_contact = None
                self.sleep(.05)
            raise NotReady('Gripper closure timeout')
        except BaseException:
            # Stop the already-authorized closing motion. Never release/open/reset.
            try:
                self._write(False, c['close_speed_register'], c['close_force_register'])
                journal.event('GRIPPER_STOP_REQUESTED')
            except BaseException as stop_error:
                journal.event('GRIPPER_STOP_UNVERIFIED', error=str(stop_error))
            raise

    def disconnect(self):
        # Closing the serial handle never writes rACT/rGTO/rPR or releases a grasp.
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(self.timeout_s+.5)
            require(not self._monitor_thread.is_alive(), 'Gripper status thread did not stop')
        self.transport.close()
