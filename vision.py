"""Camera-based boundary detection: LEFT boundary = red tape, RIGHT boundary = blue tape.
Finds each long line, fits a straight line, overlays it, and reports where the AGV is
relative to the boundaries."""
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from config import Config

RED, BLUE = (0, 0, 255), (255, 0, 0)   # BGR drawing colors


@dataclass
class Boundary:
    x_bottom: float   # fitted line x at the bottom row (full-frame px)
    x_mid: float      # fitted line x at the middle of the ROI
    p_top: tuple      # (x, y) full-frame, top of ROI
    p_bottom: tuple   # (x, y) full-frame, bottom of ROI


@dataclass
class LineResult:
    error: float | None    # -1..1, >0 = lane center is to the right (None = no line)
    left: bool
    right: bool
    breach: str | None     # "left" / "right" / "both" = AGV touching a boundary
    debug: np.ndarray


class LineDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.open_kernel = np.ones((5, 5), np.uint8)
        self.close_kernel = np.ones((cfg.close_kernel_h, 7), np.uint8)

    def _color_mask(self, hsv, ranges):
        mask = None
        for lo, hi in ranges:
            part = cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

    def process(self, frame) -> LineResult:
        c = self.cfg
        h, w = frame.shape[:2]
        y0 = int(h * c.roi_top)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame[y0:h, :], (5, 5), 0), cv2.COLOR_BGR2HSV)

        # the COLOR decides which side a line belongs to (red = left, blue = right)
        lmask = self._color_mask(hsv, c.left_ranges)
        rmask = self._color_mask(hsv, c.right_ranges)
        left = self._fit(lmask, y0)
        right = self._fit(rmask, y0)

        # lane center: both boundaries, or one boundary + known lane half-width
        if left and right:
            center = (left.x_mid + right.x_mid) / 2
        elif left:
            center = left.x_mid + c.lane_half_width_px
        elif right:
            center = right.x_mid - c.lane_half_width_px
        else:
            center = None
        error = None if center is None else float(np.clip((center - w / 2) / (w / 2), -1, 1))

        # keep-inside check: does the AGV footprint (centered, bottom row) touch a line?
        cx = w / 2
        left_b = left is not None and left.x_bottom > cx - c.agv_half_width_px
        right_b = right is not None and right.x_bottom < cx + c.agv_half_width_px
        breach = "both" if left_b and right_b else "left" if left_b else "right" if right_b else None

        return LineResult(error, left is not None, right is not None, breach,
                          self._draw(frame, lmask, rmask, y0, left, right, breach))

    def _fit(self, m, y0) -> Boundary | None:
        """Pick the longest elongated blob in this color mask and fit a straight line to it."""
        c = self.cfg
        rh = m.shape[0]
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_len = None, 0.0
        for cnt in contours:
            if cv2.contourArea(cnt) < c.min_pixels:
                continue
            if cv2.boundingRect(cnt)[3] < c.min_line_len_frac * rh:   # must stretch vertically
                continue
            (_, _), (rw, rl), _ = cv2.minAreaRect(cnt)
            long_side, short_side = max(rw, rl), max(min(rw, rl), 1.0)
            if long_side / short_side < c.min_elongation:
                continue
            if long_side > best_len:
                best, best_len = cnt, long_side
        if best is None:
            return None

        vx, vy, px, py = cv2.fitLine(best, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if abs(vy) < 0.2:      # nearly horizontal -> not a left/right boundary
            return None

        def x_at(y):
            return float(np.clip(px + (y - py) * vx / vy, -5000, 5000))

        return Boundary(x_at(rh - 1), x_at(rh / 2), (x_at(0), y0), (x_at(rh - 1), y0 + rh - 1))

    @staticmethod
    def _pt(p):
        return int(round(p[0])), int(round(p[1]))

    def _draw(self, frame, lmask, rmask, y0, left, right, breach):
        c = self.cfg
        h, w = frame.shape[:2]
        dbg = frame.copy()
        dbg[y0:h, :][lmask > 0] = RED          # raw detected pixels
        dbg[y0:h, :][rmask > 0] = BLUE

        # tint the forbidden area outside each fitted boundary
        tint = dbg.copy()
        if left:
            poly = np.array([(0, y0), self._pt(left.p_top), self._pt(left.p_bottom), (0, h - 1)])
            cv2.fillPoly(tint, [poly], RED)
        if right:
            poly = np.array([(w, y0), self._pt(right.p_top), self._pt(right.p_bottom), (w, h - 1)])
            cv2.fillPoly(tint, [poly], BLUE)
        dbg = cv2.addWeighted(tint, 0.25, dbg, 0.75, 0)

        # fitted boundary lines on top of the detected tape (white edge so they stand out)
        for b, col in ((left, RED), (right, BLUE)):
            if b:
                cv2.line(dbg, self._pt(b.p_top), self._pt(b.p_bottom), (255, 255, 255), 6)
                cv2.line(dbg, self._pt(b.p_top), self._pt(b.p_bottom), col, 3)

        # AGV footprint at the bottom: green = inside, orange = touching a boundary
        cx = w // 2
        col = (0, 165, 255) if breach else (0, 200, 0)
        cv2.rectangle(dbg, (cx - c.agv_half_width_px, h - 30), (cx + c.agv_half_width_px, h - 2), col, 2)
        cv2.line(dbg, (cx, y0), (cx, h), (255, 255, 255), 1)
        return dbg


def tune_hsv(cam_index: int):
    """Interactive HSV calibration for ONE color range. Press 'q' to print the values.
    Red needs two passes: (0-10) and (170-180). Blue is one pass (about 100-130)."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_index, backend)
    win = "HSV tune (q = print values & quit)"
    cv2.namedWindow(win)
    for name, init, mx in [("H low", 100, 179), ("S low", 120, 255), ("V low", 50, 255),
                           ("H high", 130, 179), ("S high", 255, 255), ("V high", 255, 255)]:
        cv2.createTrackbar(name, win, init, mx, lambda _: None)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = lambda n: cv2.getTrackbarPos(n, win)
        lo = (g("H low"), g("S low"), g("V low"))
        hi = (g("H high"), g("S high"), g("V high"))
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(lo), np.array(hi))
        cv2.imshow(win, np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print(f"({lo}, {hi})")
            break
    cap.release()
    cv2.destroyAllWindows()
    