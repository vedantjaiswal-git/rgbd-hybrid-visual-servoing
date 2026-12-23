"""Persistent camera process with bounded RPC; isolates native SDK hangs/crashes."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

PREFIX = b'__KINECT_REPLY__'


class KinectWorkerSession:
    def __init__(self, command=None):
        self.command = command or [sys.executable, '-u', str(Path(__file__).resolve().parents[1]/
            'scripts/diagnostics/persistent_kinect_worker.py')]
        self.process = None
        self.buffer = b''
        self.closed = False
        self.stats = dict(initialization_count=0, warmup_frames=0, captures_saved=0, stopped=False)

    def _request(self, request, timeout_s):
        deadline = time.monotonic()+timeout_s
        self.process.stdin.write((json.dumps(request)+'\n').encode())
        self.process.stdin.flush()
        while True:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                if line.startswith(PREFIX):
                    reply = json.loads(line[len(PREFIX):])
                    self.stats.update(reply['stats'], worker_pid=self.process.pid)
                    if 'error' in reply:
                        raise RuntimeError('Kinect worker: '+reply['error'])
                    return reply.get('metadata')
                print(line.decode(errors='replace'), flush=True)
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RuntimeError('Kinect worker acquisition timed out; no observation accepted')
            if not select.select([self.process.stdout], [], [], remaining)[0]:
                continue
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError('Kinect worker exited; no observation accepted')
            self.buffer += chunk

    def capture_to(self, output, timeout_s=30.):
        if self.closed:
            raise RuntimeError('Kinect worker session closed; no automatic restart/frame reuse')
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        try:
            return self._request(dict(operation='capture', output=str(Path(output).resolve()),
                                      timeout_s=timeout_s), timeout_s)
        except BaseException:
            try:
                self.close()
            except Exception as exc:
                self.stats['cleanup_error'] = str(exc)
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process is None:
            return
        error = None
        try:
            if self.process.poll() is None:
                self._request(dict(operation='close'), 3.)
            if not self.stats.get('stopped'):
                raise RuntimeError('Camera stop acknowledgment unavailable')
        except Exception as exc:
            error = exc
        finally:
            try:
                self.process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=1.)
                self.stats['worker_force_terminated'] = True
            self.process.stdin.close()
            self.process.stdout.close()
        if error is not None:
            raise RuntimeError('Persistent camera cleanup failed: '+str(error)) from error
