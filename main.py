#!/usr/bin/env python3
"""AGV perception program: camera line detection + LiDAR distances.
No motor output and no controller - it only senses and reports.

  python main.py --tune --cam 1                      # calibrate one HSV color range
  python main.py --show --no-lidar --cam 1           # camera only
  python main.py --show --lidar-port COM4 --cam 1    # camera + LiDAR
Press 'q' in the preview window or Ctrl+C to stop.
"""
import argparse
import sys
import time

import cv2

from config import CFG
from lidar import LidarReader
from station import StationDetector
from vision import LineDetector, tune_hsv


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="HSV calibration tool")
    ap.add_argument("--show", action="store_true", help="show debug window")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-station", action="store_true", help="disable ArUco station detection")
    ap.add_argument("--cam", type=int, default=CFG.cam_index)
    ap.add_argument("--lidar-port", default=CFG.lidar_port)
    return ap.parse_args()


def open_camera(index: int):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.frame_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_h)
    return cap


def read_lidar(lidar: LidarReader):
    """Closest distance (m) in front / left / right sectors, or None if LiDAR is off/dead."""
    if not lidar.enabled:
        return None
    if not lidar.alive():
        return {"ok": False}
    fh = CFG.front_half_angle
    return {"ok": True,
            "front": lidar.sector_min(-fh, fh),
            "left": lidar.sector_min(240, 300),
            "right": lidar.sector_min(60, 120)}


def line_text(res) -> str:
    err = "none" if res.error is None else f"{res.error:+.2f}"
    return (f"line: L={'yes' if res.left else 'no'} R={'yes' if res.right else 'no'} "
            f"err={err} breach={res.breach}")


def _m(d: float) -> str:
    return "clear" if d == float("inf") else f"{d:.2f}m"


def lidar_text(lid) -> str:
    if lid is None:
        return "lidar: off"
    if not lid["ok"]:
        return "lidar: NO DATA"
    alerts = []
    if lid["front"] < CFG.stop_dist_m:
        alerts.append("FRONT-CLOSE")
    elif lid["front"] < CFG.slow_dist_m:
        alerts.append("FRONT-NEAR")
    if min(lid["left"], lid["right"]) < CFG.side_stop_m:
        alerts.append("SIDE-CLOSE")
    return (f"lidar: front={_m(lid['front'])} left={_m(lid['left'])} "
            f"right={_m(lid['right'])} {' '.join(alerts)}").strip()


def main():
    args = parse_args()
    if args.tune:
        return tune_hsv(args.cam)

    cap = open_camera(args.cam)
    detector = LineDetector(CFG)
    lidar = LidarReader(None if args.no_lidar else args.lidar_port, CFG.lidar_offset_deg)
    lidar.start()

    station = None
    if not args.no_station:
        try:
            station = StationDetector(CFG)
        except (RuntimeError, ValueError) as e:
            print(f"station detection disabled: {e}")

    last_print = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                time.sleep(0.1)
                continue

            res = detector.process(frame)
            lid = read_lidar(lidar)
            st = station.update(frame) if station else None
            l1, l2 = line_text(res), lidar_text(lid)
            l3 = st.text() if st else "station: off"

            now = time.time()
            if now - last_print >= 0.2:          # print ~5 times per second
                print(f"{l1} | {l2} | {l3}")
                last_print = now

            if args.show:
                if st:
                    station.draw(res.debug, st)
                for i, text in enumerate((l1, l2, l3)):
                    cv2.putText(res.debug, text, (10, 25 + 25 * i),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("AGV", res.debug)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        lidar.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()