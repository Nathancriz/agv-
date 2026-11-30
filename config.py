"""All tunable parameters in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- camera
    cam_index: int = 1
    frame_w: int = 640
    frame_h: int = 480
    roi_top: float = 0.55            # use only the bottom 45% of the image (floor ahead)

    # --- line detection (HSV). LEFT boundary = RED tape, RIGHT boundary = BLUE tape.
    # Each side is a tuple of (low, high) HSV ranges. Red needs two ranges because its hue
    # wraps around 0/180. Tune S/V "low" values for your lighting (`python main.py --tune`).
    left_ranges: tuple = (((0, 120, 70), (10, 255, 255)),
                          ((170, 120, 70), (180, 255, 255)))
    right_ranges: tuple = (((100, 120, 50), (130, 255, 255)),)
    close_kernel_h: int = 31         # joins gaps along the line (glare); lower if lines merge
    min_pixels: int = 300            # min blob area (px) to be considered a line
    min_line_len_frac: float = 0.35  # blob must stretch at least this fraction of the ROI height
    min_elongation: float = 2.5      # blob long side / short side (rejects round/blocky dark spots)
    lane_half_width_px: int = 220    # half the lane width seen in the ROI (calibrate!)

    # --- keep-inside guard
    agv_half_width_px: int = 120     # half the AGV width at the bottom of the image (calibrate!)
    breach_turn: float = 0.8         # rad/s push-back when the AGV touches a boundary

    # --- control
    kp: float = 1.2
    kd: float = 0.25
    base_speed: float = 0.30         # m/s
    max_angular: float = 1.0         # rad/s
    lost_timeout_s: float = 0.7      # hold last steering this long after losing both lines

    # --- lidar (angle = degrees clockwise from front, RPLidar default)
    lidar_offset_deg: float = 0.0
    front_half_angle: float = 20.0
    stop_dist_m: float = 0.50
    slow_dist_m: float = 1.00
    side_stop_m: float = 0.20
    fallback_max_wall_m: float = 2.0  # lidar centering only if both walls are this close

    # --- ports
    lidar_port: str = "/dev/ttyUSB0"
    motor_port: str = "/dev/ttyACM0"
    motor_baud: int = 115200


CFG = Config()