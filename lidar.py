"""LiDAR reader (RPLidar). Replace _loop() if you use another model."""
import threading
import time

import numpy as np


class LidarReader:
    """Background thread keeping the latest 360-bin scan (meters, inf = no data)."""

    def __init__(self, port: str | None, offset_deg: float = 0.0):
        self.port, self.offset = port, offset_deg
        self.bins = np.full(360, np.inf)
        self.stamp = 0.0
        self._lock = threading.Lock()
        self._run = False

    @property
    def enabled(self) -> bool:
        return self.port is not None

    def start(self):
        if not self.enabled:
            return
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        from rplidar import RPLidar  # pip install rplidar-roboticia
        lidar = RPLidar(self.port)
        try:
            for scan in lidar.iter_scans():
                if not self._run:
                    break
                b = np.full(360, np.inf)
                for _q, ang, dist in scan:
                    if dist > 0:
                        b[int(round(ang + self.offset)) % 360] = dist / 1000.0
                with self._lock:
                    self.bins, self.stamp = b, time.time()
        finally:
            lidar.stop()
            lidar.stop_motor()
            lidar.disconnect()

    def alive(self) -> bool:
        return self.enabled and (time.time() - self.stamp) < 1.0

    def sector_min(self, a0: float, a1: float) -> float:
        """Closest distance (m) between angles a0..a1 (deg, wraps around 360)."""
        idx = np.arange(int(a0), int(a1) + 1) % 360
        with self._lock:
            return float(np.min(self.bins[idx]))

    def stop(self):
        self._run = False