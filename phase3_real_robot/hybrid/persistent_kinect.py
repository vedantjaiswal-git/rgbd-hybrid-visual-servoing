"""Run-local synchronized Kinect session; no robot or ROS interfaces.

SDK system timestamps share time.perf_counter_ns() (installed pyk4a capture.py).
Both exposures must be newer than this request boundary, never buffered motion
frames. Device timestamps must also increase across accepted captures.
"""
import time
from pathlib import Path

from scripts.capture_azure_kinect_rgbd import save_capture


def make_camera():
    from pyk4a import PyK4A, Config, ColorResolution, DepthMode, FPS
    return PyK4A(Config(color_resolution=ColorResolution.RES_720P,
        depth_mode=DepthMode.NFOV_UNBINNED, camera_fps=FPS.FPS_30,
        synchronized_images_only=True))


class PersistentKinect:
    def __init__(self, factory=None):
        self.factory = factory or make_camera
        self.camera = None
        self.closed = False
        self.last_device_stamps = (0, 0)
        self.stats = dict(initialization_count=0, warmup_frames=0, captures_saved=0,
                          stale_frames_discarded=0, stopped=False)

    def close(self):
        camera, self.camera = self.camera, None
        self.closed = True
        if camera is not None:
            camera.stop()
            self.stats['stopped'] = True

    def capture_to(self, output, timeout_s=30.):
        if self.closed:
            raise RuntimeError('Persistent camera session closed; no frame reuse or automatic restart')
        start = time.monotonic()
        deadline = start+timeout_s
        # The boundary is established AFTER the runner's stationary acquisition.
        boundary = time.perf_counter_ns()
        def read():
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RuntimeError('Fresh synchronized camera capture timed out')
            return self.camera.get_capture(timeout=max(1, min(2000, int(remaining*1000))))
        try:
            if self.camera is None:
                self.camera = self.factory()
                self.camera.start()
                self.stats['initialization_count'] += 1
                print('PERSISTENT KINECT: initialized once; warming up 10 frames', flush=True)
                for _ in range(10):
                    read()
                    self.stats['warmup_frames'] += 1
            discarded = 0
            while True:
                capture = read()
                if capture.color is None or capture.depth is None:
                    raise RuntimeError('Missing synchronized color/depth or color-aligned depth; no observation accepted')
                host = (capture.color_system_timestamp_nsec, capture.depth_system_timestamp_nsec)
                device = (capture.color_timestamp_usec, capture.depth_timestamp_usec)
                if any(stamp <= 0 for stamp in (*host, *device)):
                    raise RuntimeError('Missing camera exposure timestamps; no observation accepted')
                if (min(host) <= boundary or any(stamp <= previous for stamp, previous in zip(device, self.last_device_stamps))):
                    discarded += 1
                    self.stats['stale_frames_discarded'] += 1
                    continue
                if capture.transformed_depth is None:
                    raise RuntimeError('Missing color-aligned depth; no observation accepted')
                received = time.perf_counter_ns()
                if max(host) > received or time.monotonic() >= deadline:
                    raise RuntimeError('Invalid camera timestamp clock or expired acquisition deadline')
                output = Path(output)
                output.mkdir(exist_ok=False)
                metadata = save_capture(capture, output, dict(camera_acquisition='persistent',
                    capture_request_perf_counter_ns=boundary,
                    color_system_timestamp_nsec=host[0], depth_system_timestamp_nsec=host[1],
                    color_device_timestamp_usec=device[0], depth_device_timestamp_usec=device[1],
                    received_perf_counter_ns=received, stale_frames_discarded_this_capture=discarded,
                    camera_initialization_count=self.stats['initialization_count'],
                    warmup_frames_total=self.stats['warmup_frames'],
                    fresh_frame_acquisition_elapsed_s=time.monotonic()-start))
                self.last_device_stamps = device
                self.stats['captures_saved'] += 1
                return metadata
        except BaseException:
            self.close()
            raise
