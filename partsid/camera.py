"""Frame sources: a real Intel RealSense (RGB + depth aligned to RGB) or a replay of saved frames."""
from pathlib import Path
import numpy as np
from .core import Intrinsics, load_frame


class ReplayCamera:
    def __init__(self, path):
        p = Path(path)
        self.files = sorted(p.rglob("*.npz")) if p.is_dir() else [p]
        if not self.files: raise FileNotFoundError(f"no .npz frames under {path}")
        self.i = 0

    def grab(self):
        f = self.files[self.i % len(self.files)]; self.i += 1
        return load_frame(f)

    def close(self): pass


class RealSenseCamera:
    """Read-only: configures the camera and grabs frames. Never touches a robot."""

    def __init__(self, width=848, height=480, fps=30, laser_mw=150, preset="High Accuracy", lock=False, settle=30):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise SystemExit("pyrealsense2 is not installed (pip install pyrealsense2)") from e
        self.rs = rs
        if not rs.context().query_devices().size():
            raise SystemExit("No RealSense found. Check the USB 3 cable/port (lsusb | grep -i intel) and try again.")
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)
        self.dev = prof.get_device()
        self.depth_sensor = self.dev.first_depth_sensor()
        self.scale_mm = self.depth_sensor.get_depth_scale() * 1000.0
        self._set(self.depth_sensor, rs.option.emitter_enabled, 1)
        self._set(self.depth_sensor, rs.option.laser_power, laser_mw)
        if preset and self.depth_sensor.supports(rs.option.visual_preset):
            r = self.depth_sensor.get_option_range(rs.option.visual_preset)
            for v in range(int(r.min), int(r.max) + 1):
                if self.depth_sensor.get_option_value_description(rs.option.visual_preset, v) == preset:
                    self.depth_sensor.set_option(rs.option.visual_preset, v)
        self.align = rs.align(rs.stream.color)
        self.spatial, self.temporal = rs.spatial_filter(), rs.temporal_filter()      # no hole-filling: it invents depth
        self.K = None
        for _ in range(settle): self.pipe.wait_for_frames()
        if lock: self.lock_exposure()

    def _set(self, sensor, opt, val):
        try:
            if sensor.supports(opt):
                r = sensor.get_option_range(opt); sensor.set_option(opt, min(max(val, r.min), r.max))
        except Exception as e:
            print(f"  note: could not set {opt}: {e}")

    def lock_exposure(self):
        """Freeze exposure, gain and white balance at their current auto values so room-light changes don't shift the image."""
        rs = self.rs
        for s in self.dev.query_sensors():
            if s.supports(rs.option.enable_auto_exposure):
                e, g = s.get_option(rs.option.exposure), s.get_option(rs.option.gain)
                s.set_option(rs.option.enable_auto_exposure, 0); s.set_option(rs.option.exposure, e); s.set_option(rs.option.gain, g)
            if s.supports(rs.option.enable_auto_white_balance):
                wb = s.get_option(rs.option.white_balance)
                s.set_option(rs.option.enable_auto_white_balance, 0); s.set_option(rs.option.white_balance, wb)
        print("  exposure, gain and white balance locked at current values")

    def grab(self, n=5):
        rs = self.rs
        for _ in range(n):                                    # a few frames so the temporal filter can settle
            fs = self.pipe.wait_for_frames()
            d = self.temporal.process(self.spatial.process(fs.get_depth_frame()))
        fs = self.align.process(self.pipe.wait_for_frames())
        color = fs.get_color_frame()
        d = self.temporal.process(self.spatial.process(fs.get_depth_frame()))
        i = color.profile.as_video_stream_profile().intrinsics
        self.K = Intrinsics(i.fx, i.fy, i.ppx, i.ppy, i.width, i.height)
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale_mm
        return np.asanyarray(color.get_data()).copy(), depth, self.K

    def close(self):
        try: self.pipe.stop()
        except Exception: pass
