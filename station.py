#!/usr/bin/env python3
"""ArUco station markers: detection + a station list you manage from the terminal.
Perception only: it reports what it sees and never drives or stops anything.

Needs OpenCV 4.7+ (pip install opencv-python). Optional: pip install reportlab (printable PDF).

  python station.py --add Loading Bay        # new station: next free ID + marker files
  python station.py --add "Dock 2" --id 10   # choose the marker ID yourself
  python station.py --remove 4               # forget a station
  python station.py --list                   # show all stations
  python station.py --make 1 2               # re-create the marker files of existing stations
  python station.py --cam 1                  # live test with the camera (q = quit)

The list is stored in stations.json. A running main.py / station.py notices changes to that
file within about half a second, so a new station works immediately, without a restart.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import CFG, Config

aruco = getattr(cv2, "aruco", None)
MAGENTA = (255, 0, 255)   # BGR overlay color for station markers
HERE = os.path.dirname(os.path.abspath(__file__))
STATIONS_FILE = os.path.join(HERE, "stations.json")
MARKERS_DIR = os.path.join(HERE, "markers")


# ---------------------------------------------------------------- station list
class StationStore:
    """Station list (marker ID -> name) saved in a JSON file, reloaded when the file changes."""

    def __init__(self, path: str, seed: dict, max_id: int):
        self.path, self.max_id = path, max_id
        self.stations: dict = {}
        self._mtime = None
        if not os.path.exists(path):
            self._save({int(k): str(v) for k, v in seed.items()})
        self.reload(force=True)

    def _save(self, stations: dict):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in sorted(stations.items())}, f, indent=2,
                      ensure_ascii=False)
        os.replace(tmp, self.path)           # atomic: a reader never sees a half-written file

    def reload(self, force: bool = False) -> bool:
        """Re-read the file if it changed. Returns True if the list was updated."""
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return False
        if not force and mtime == self._mtime:
            return False
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.stations = {int(k): str(v) for k, v in data.items()}
        except (OSError, ValueError):
            return False                      # locked or half-written: keep old list, retry later
        self._mtime = mtime
        return True

    def _commit(self):
        self._save(self.stations)
        self._mtime = os.path.getmtime(self.path)

    def add(self, name: str, marker_id: int | None = None) -> int:
        name = name.strip()
        if not name:
            raise ValueError("station name is empty")
        self.reload(force=True)
        if marker_id is None:
            free = [i for i in range(1, self.max_id) if i not in self.stations]
            if not free:
                raise ValueError("no free marker IDs left in this dictionary")
            marker_id = free[0]
        elif not 0 <= marker_id < self.max_id:
            raise ValueError(f"ID must be between 0 and {self.max_id - 1} for {CFG.aruco_dict}")
        elif marker_id in self.stations:
            raise ValueError(f"ID {marker_id} is already used by '{self.stations[marker_id]}'")
        self.stations[marker_id] = name
        self._commit()
        return marker_id

    def remove(self, marker_id: int) -> str:
        self.reload(force=True)
        if marker_id not in self.stations:
            raise ValueError(f"no station with ID {marker_id}")
        name = self.stations.pop(marker_id)
        self._commit()
        return name


# ---------------------------------------------------------------- results
@dataclass
class Marker:
    id: int
    name: str
    corners: np.ndarray    # (4, 2) float32: top-left, top-right, bottom-right, bottom-left
    center: tuple          # (x, y) in the full frame
    width_px: float        # apparent marker width in pixels
    distance_m: float      # rough floor distance ahead of the camera


@dataclass
class StationResult:
    markers: list          # confirmed markers (list of Marker)
    nearest: Marker | None
    state: str             # NONE / FAR / APPROACH / STOP_ZONE

    def text(self) -> str:
        if self.nearest is None:
            return "station: none"
        m = self.nearest
        return f"station: {m.name} (ID {m.id}) {m.distance_m:.2f}m {self.state}"


# ---------------------------------------------------------------- detector
class StationDetector:
    def __init__(self, cfg: Config, store: StationStore | None = None):
        if aruco is None:
            raise RuntimeError("cv2.aruco not found. Use: pip install opencv-python (4.7+), "
                               "or opencv-contrib-python for older versions.")
        self.cfg = cfg
        dict_id = getattr(aruco, cfg.aruco_dict, None)
        if dict_id is None:
            raise ValueError(f"unknown aruco_dict '{cfg.aruco_dict}' (example: DICT_4X4_50)")

        # works with both the new (4.7+) and the old OpenCV ArUco API
        if hasattr(aruco, "getPredefinedDictionary"):
            self.dictionary = aruco.getPredefinedDictionary(dict_id)
        else:
            self.dictionary = aruco.Dictionary_get(dict_id)
        if hasattr(aruco, "ArucoDetector"):
            self._detector = aruco.ArucoDetector(self.dictionary, aruco.DetectorParameters())
            self._params = None
        else:
            self._detector = None
            self._params = aruco.DetectorParameters_create()

        self.max_id = self._dictionary_size()
        # config.py "stations" is only the starting list used when stations.json doesn't exist yet
        self.store = store or StationStore(STATIONS_FILE, getattr(cfg, "stations", {}), self.max_id)
        self._seen = {}          # marker id -> number of consecutive frames it was seen
        self._last_check = 0.0

    def _dictionary_size(self) -> int:
        try:
            return int(self.dictionary.bytesList.shape[0])
        except Exception:
            m = re.search(r"_(\d+)$", self.cfg.aruco_dict)
            return int(m.group(1)) if m else 50

    def _detect_raw(self, gray):
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, self.dictionary, parameters=self._params)
        return corners, ids

    def update(self, frame) -> StationResult:
        c = self.cfg
        now = time.time()
        if now - self._last_check >= 0.5:        # pick up stations added from another terminal
            self._last_check = now
            if self.store.reload():
                print(f"[station] list updated: {self.store.stations}")
        stations = self.store.stations

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids = self._detect_raw(gray)

        f_px = (frame.shape[1] / 2) / math.tan(math.radians(c.camera_hfov_deg) / 2)
        found, seen_now = [], set()
        if ids is not None:
            for quad, mid in zip(corners, ids.flatten()):
                mid = int(mid)
                if mid not in stations:
                    continue                      # unknown ID -> probably a false detection
                seen_now.add(mid)
                quad = quad.reshape(4, 2).astype(np.float32)
                width = (np.linalg.norm(quad[0] - quad[1]) + np.linalg.norm(quad[3] - quad[2])) / 2
                rng = f_px * c.marker_size_m / max(width, 1e-6)           # line-of-sight distance
                dist = math.sqrt(max(rng ** 2 - c.camera_height_m ** 2, 0.0))   # floor distance
                cx, cy = quad.mean(axis=0)
                found.append(Marker(mid, stations[mid], quad, (float(cx), float(cy)),
                                    float(width), dist))

        # report a marker only after it was seen in `confirm_frames` frames in a row
        self._seen = {i: self._seen.get(i, 0) + 1 for i in seen_now}
        markers = [m for m in found if self._seen[m.id] >= c.confirm_frames]

        nearest = min(markers, key=lambda m: m.distance_m) if markers else None
        if nearest is None:
            state = "NONE"
        elif nearest.distance_m <= c.station_stop_dist_m:
            state = "STOP_ZONE"
        elif nearest.distance_m <= c.station_slow_dist_m:
            state = "APPROACH"
        else:
            state = "FAR"
        return StationResult(markers, nearest, state)

    @staticmethod
    def draw(frame, result: StationResult):
        for m in result.markers:
            pts = m.corners.astype(int).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], True, MAGENTA, 3)
            x, y = int(pts[0, 0, 0]), int(pts[0, 0, 1])
            cv2.putText(frame, f"{m.name} {m.distance_m:.2f}m", (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, MAGENTA, 2)

    # ------------------------------------------------------------ marker images
    def make_marker(self, marker_id: int, side_px: int = 600):
        """Marker image with a white margin of one cell (the detector needs the margin)."""
        if not 0 <= marker_id < self.max_id:
            raise ValueError(f"ID must be between 0 and {self.max_id - 1} for {self.cfg.aruco_dict}")
        if hasattr(aruco, "generateImageMarker"):
            img = aruco.generateImageMarker(self.dictionary, marker_id, side_px)
        else:
            img = aruco.drawMarker(self.dictionary, marker_id, side_px)
        b = side_px // 6   # one cell for a 4x4 marker (4 data cells + 2 border cells)
        return cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=255)


# ---------------------------------------------------------------- marker files
def save_marker_files(det: StationDetector, marker_id: int):
    """Write markers/marker_<id>.png and (if reportlab is installed) markers/station_<id>.pdf."""
    os.makedirs(MARKERS_DIR, exist_ok=True)
    png = os.path.join(MARKERS_DIR, f"marker_{marker_id}.png")
    cv2.imwrite(png, det.make_marker(marker_id, 600))

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.pdfgen import canvas
    except ImportError:
        return png, None

    name = det.store.stations.get(marker_id, f"ID {marker_id}")
    name = name.encode("latin-1", "replace").decode("latin-1")   # built-in PDF font is Latin-1
    pdf = os.path.join(MARKERS_DIR, f"station_{marker_id}.pdf")
    hi = os.path.join(MARKERS_DIR, f"_tmp_{marker_id}.png")
    cv2.imwrite(hi, det.make_marker(marker_id, 1200))
    size_cm = det.cfg.marker_size_m * 100
    img_cm = size_cm * 4 / 3                       # image is 4/3 wider than the black square
    W, H = A4
    c = canvas.Canvas(pdf, pagesize=A4)
    x, y = (W - img_cm * cm) / 2, H - 3.5 * cm - img_cm * cm
    c.drawImage(hi, x, y, width=img_cm * cm, height=img_cm * cm)
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(W / 2, H - 2.2 * cm, f"ArUco ID {marker_id}  -  {name}")
    c.setFont("Helvetica", 11)
    c.drawCentredString(W / 2, y - 1.0 * cm,
                        f"Dictionary {det.cfg.aruco_dict}. Black square = {size_cm:.0f} cm. "
                        "Print at 100% (turn OFF 'fit to page').")
    c.setLineWidth(1.5)                            # scale check: must measure 10 cm when printed
    c.line(W / 2 - 5 * cm, y - 2.2 * cm, W / 2 + 5 * cm, y - 2.2 * cm)
    c.line(W / 2 - 5 * cm, y - 2.0 * cm, W / 2 - 5 * cm, y - 2.4 * cm)
    c.line(W / 2 + 5 * cm, y - 2.0 * cm, W / 2 + 5 * cm, y - 2.4 * cm)
    c.setFont("Helvetica", 10)
    c.drawCentredString(W / 2, y - 3.0 * cm, "Scale check: this line must measure 10 cm")
    c.save()
    os.remove(hi)
    return png, pdf


def report_files(png, pdf, size_cm):
    print(f"  image : {png}")
    if pdf:
        print(f"  print : {pdf}  (A4, black square {size_cm:.0f} cm - print at 100%)")
    else:
        print(f"  print : install reportlab for a ready-to-print PDF (pip install reportlab), "
              f"or print the image {size_cm * 4 / 3:.1f} cm wide")


# ---------------------------------------------------------------- command line
def run_live(cam_index):
    det = StationDetector(CFG)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.frame_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_h)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            res = det.update(frame)
            det.draw(frame, res)
            cv2.putText(frame, res.text(), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("station test (q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="ArUco station markers")
    ap.add_argument("--add", nargs="+", metavar="NAME", help="add a station and create its marker")
    ap.add_argument("--id", type=int, help="marker ID to use with --add (default: next free)")
    ap.add_argument("--remove", type=int, metavar="ID", help="remove a station")
    ap.add_argument("--list", action="store_true", help="list stations")
    ap.add_argument("--make", type=int, nargs="+", metavar="ID", help="re-create marker files")
    ap.add_argument("--cam", type=int, default=CFG.cam_index)
    a = ap.parse_args()

    if not (a.add or a.remove is not None or a.list or a.make):
        return run_live(a.cam)

    det = StationDetector(CFG)
    store, size_cm = det.store, CFG.marker_size_m * 100
    try:
        if a.add:
            name = " ".join(a.add)
            sid = store.add(name, a.id)
            print(f"Added station {sid}: '{name}'")
            report_files(*save_marker_files(det, sid), size_cm)
            print("A running main.py / station.py picks it up automatically (about 0.5 s).")
        if a.remove is not None:
            print(f"Removed station {a.remove}: '{store.remove(a.remove)}'")
        for i in a.make or []:
            if i not in store.stations:
                raise ValueError(f"no station with ID {i} (use --add first)")
            print(f"Marker files for station {i}: '{store.stations[i]}'")
            report_files(*save_marker_files(det, i), size_cm)
        if a.list:
            print(f"{CFG.aruco_dict}: {len(store.stations)} of {det.max_id} IDs used  ({store.path})")
            for i, n in sorted(store.stations.items()):
                print(f"  ID {i:>2}  {n}")
    except ValueError as e:
        print(f"error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    #.\.venv\Scripts\python.exe .\station.py --list
#.\.venv\Scripts\python.exe .\station.py --
#.\.venv\Scripts\python.exe .\station.py --make 
