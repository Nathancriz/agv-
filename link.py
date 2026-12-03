#!/usr/bin/env python3
"""PC -> ESP32 link: sends the computer-vision / LiDAR / station readings over USB serial.
The PC only reports what it sees. The ESP32 decides how to steer, slow down and stop.

Needs: pip install pyserial

Message (one ASCII line, sent up to ~25 times per second; it is also the ESP32's heartbeat):

    $AGV,seq,err,lines,breach,front,left,right,stn_id,stn_dist,stn_state*HH\\n

  seq        0..65535, rolls over (lets the ESP32 notice lost messages)
  err        lane-center error x1000, -1000..1000, positive = lane is to the RIGHT (steer right).
             9999 = no line visible
  lines      bitmask: 1 = left (red) line seen, 2 = right (blue) line seen
  breach     0 none, 1 touching left line, 2 touching right line, 3 both
  front/left/right   LiDAR closest distance in mm. -1 = LiDAR off / no data, 32000 = nothing detected
  stn_id     nearest station marker ID, -1 = none
  stn_dist   its estimated floor distance in mm, -1 = none
  stn_state  0 NONE, 1 FAR, 2 APPROACH, 3 STOP_ZONE
  HH         checksum: XOR of every character between '$' and '*', two hex digits

On exit the PC sends   $BYE*HH   (so the ESP32 can stop at once). If messages simply stop
arriving (crash, unplugged cable, camera frozen) the ESP32 must stop by itself after ~0.3-0.5 s.
The ESP32 may send text lines back (status, debug): read them with EspLink.read_lines().
main.py prints them with an [esp32] prefix.

Test without the camera:
  python link.py                      # dry run: prints the messages
  python link.py --port COM5          # sends demo values to the ESP32
"""
import argparse
import math
import threading
import time
from collections import deque
from types import SimpleNamespace

NO_LINE = 9999        # err value when no line is visible
CLEAR_MM = 32000      # LiDAR: nothing detected in that direction
NO_DATA = -1
STATE_CODE = {"NONE": 0, "FAR": 1, "APPROACH": 2, "STOP_ZONE": 3}
BREACH_CODE = {None: 0, "left": 1, "right": 2, "both": 3}


# ---------------------------------------------------------------- message building
def checksum(payload: str) -> int:
    c = 0
    for ch in payload.encode("ascii"):
        c ^= ch
    return c


def frame(payload: str) -> bytes:
    return f"${payload}*{checksum(payload):02X}\n".encode("ascii")


def _mm(meters) -> int:
    if meters is None or (isinstance(meters, float) and math.isnan(meters)):
        return NO_DATA
    if math.isinf(meters):
        return CLEAR_MM
    return min(int(round(meters * 1000)), CLEAR_MM)


def build_payload(seq: int, res, lid=None, st=None) -> str:
    """res = LineResult, lid = dict from read_lidar() or None, st = StationResult or None."""
    err = NO_LINE if res.error is None else int(round(max(-1.0, min(1.0, res.error)) * 1000))
    lines = (1 if res.left else 0) | (2 if res.right else 0)
    breach = BREACH_CODE.get(res.breach, 0)

    if lid is None or not lid.get("ok", False):
        front = left = right = NO_DATA
    else:
        front, left, right = _mm(lid["front"]), _mm(lid["left"]), _mm(lid["right"])

    if st is not None and st.nearest is not None:
        sid, sdist = st.nearest.id, int(round(st.nearest.distance_m * 1000))
    else:
        sid, sdist = -1, -1
    sstate = STATE_CODE.get(st.state, 0) if st is not None else 0

    return f"AGV,{seq},{err},{lines},{breach},{front},{left},{right},{sid},{sdist},{sstate}"


# ---------------------------------------------------------------- serial link
class EspLink:
    """port=None -> dry run (messages are printed instead of sent)."""

    def __init__(self, port, baud=115200, send_hz=25.0, settle_s=2.0):
        self.port, self.baud = port, baud
        self.min_dt = 1.0 / send_hz
        self.dry = port is None
        self.ser = None
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.last_send = 0.0
        self.last_reconnect = 0.0
        self.last_reply = ""
        self._replies = deque(maxlen=200)
        self._run = True
        self._serial = None
        if self.dry:
            return
        import serial                      # pip install pyserial
        self._serial = serial
        self._open(wait=settle_s)
        threading.Thread(target=self._read_loop, daemon=True).start()

    # ---- connection
    def _open(self, wait: float = 0.0) -> bool:
        s = self._serial
        try:
            ser = s.Serial()
            ser.port, ser.baudrate = self.port, self.baud
            ser.timeout, ser.write_timeout = 0.1, 0.05
            ser.dtr = False                # try not to reset the ESP32 when the port opens
            ser.rts = False                # (depends on the board/driver)
            ser.open()
        except (s.SerialException, OSError) as e:
            print(f"[esp32] cannot open {self.port}: {e}")
            self.ser = None
            return False
        if wait:
            time.sleep(wait)               # the board may still be booting
            ser.reset_input_buffer()
        self.ser = ser
        print(f"[esp32] connected on {self.port} @ {self.baud}")
        return True

    def _drop_connection(self, why):
        print(f"[esp32] connection lost ({why}); retrying every second")
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None

    def connected(self) -> bool:
        return self.dry or self.ser is not None

    # ---- sending
    def send(self, res, lid=None, st=None) -> bool:
        """Call once per camera frame. Rate-limited to send_hz. Returns True if a message went out."""
        now = time.time()
        if now - self.last_send < self.min_dt:
            return False
        self.last_send = now
        return self._write(frame(build_payload(self.seq, res, lid, st)), count=True)

    def _write(self, data: bytes, count: bool = False) -> bool:
        if self.dry:
            print(data.decode("ascii").strip())
        else:
            if self.ser is None:
                now = time.time()
                if now - self.last_reconnect < 1.0 or not self._reconnect(now):
                    return False
            try:
                self.ser.write(data)
            except self._serial.SerialTimeoutException:
                self.dropped += 1          # ESP32 not reading fast enough: skip this message
                return False
            except (self._serial.SerialException, OSError) as e:
                self._drop_connection(e)
                return False
        if count:
            self.sent += 1
            self.seq = (self.seq + 1) & 0xFFFF
        return True

    def _reconnect(self, now) -> bool:
        self.last_reconnect = now
        return self._open()

    # ---- replies from the ESP32 (status / debug text)
    def _read_loop(self):
        while self._run:
            ser = self.ser
            if ser is None:
                time.sleep(0.2)
                continue
            try:
                line = ser.readline()
            except Exception:
                time.sleep(0.2)
                continue
            text = line.decode("ascii", "replace").strip() if line else ""
            if text:
                self.last_reply = text
                self._replies.append(text)

    def read_lines(self) -> list:
        """Text lines the ESP32 sent since the last call (status / debug)."""
        out = []
        while self._replies:
            out.append(self._replies.popleft())
        return out

    # ---- misc
    def status(self) -> str:
        if self.dry:
            return "esp32: dry-run"
        if self.ser is None:
            return f"esp32: {self.port} DISCONNECTED"
        return f"esp32: {self.port} ok #{self.sent}"

    def close(self):
        """Tell the ESP32 we are leaving (it should stop), then close the port."""
        try:
            self._write(frame("BYE"))
        except Exception:
            pass
        self._run = False
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None


# ---------------------------------------------------------------- demo / test tool
def _demo(link: EspLink, hz: float, count: int):
    n = 0
    try:
        while count == 0 or n < count:
            t = time.time()
            res = SimpleNamespace(error=0.5 * math.sin(t), left=True, right=True, breach=None)
            lid = {"ok": True, "front": 1.5 + math.sin(t / 3), "left": 0.6, "right": 0.7}
            phase = int(t / 3) % 4                                   # NONE, FAR, APPROACH, STOP_ZONE
            state = ["NONE", "FAR", "APPROACH", "STOP_ZONE"][phase]
            near = SimpleNamespace(id=2, distance_m=[0, 1.2, 0.5, 0.2][phase]) if phase else None
            link.send(res, lid, SimpleNamespace(nearest=near, state=state))
            for line in link.read_lines():
                print(f"[esp32] {line}")
            n += 1
            time.sleep(1.0 / hz / 2)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="send demo readings to the ESP32 (or print them)")
    ap.add_argument("--port", default=None, help="serial port, e.g. COM5. Omit for a dry run.")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--hz", type=float, default=25.0)
    ap.add_argument("--count", type=int, default=0, help="stop after N messages (0 = until Ctrl+C)")
    a = ap.parse_args()
    _demo(EspLink(a.port, a.baud, a.hz), a.hz, a.count)