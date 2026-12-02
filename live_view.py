"""Optional LiDAR sector HUD for live navigation; never read by the policy."""

import cv2
import numpy as np

import config

_WINDOW = "UAV LiDAR sectors"


def goal_bearing_to_sector(bearing_deg: float) -> tuple:
    """Map a relative goal bearing to the nearest forward LiDAR sector."""
    half_fov = config.LIDAR_HFOV_DEG / 2.0
    visible = abs(bearing_deg) <= half_fov
    norm = float(np.clip(bearing_deg / half_fov, -1.0, 1.0))
    return (norm + 1.0) / 2.0 * (config.LIDAR_NUM_SECTORS - 1), visible


def show(closeness: np.ndarray, goal_sector: float, goal_visible: bool,
         action_sector: float, distance: float, step_count: int):
    """Render sector closeness bars and goal/executed-direction markers."""
    if not config.LIVE_VIEW:
        return
    try:
        n = len(closeness)
        cell_w, height = 70, 180
        img = np.zeros((height, n * cell_w, 3), dtype=np.uint8)
        for i, value in enumerate(np.clip(closeness, 0.0, 1.0)):
            x0 = i * cell_w
            cv2.rectangle(img, (x0 + 5, 15), (x0 + cell_w - 5, height - 25), (45, 45, 45), -1)
            bar_h = int(value * (height - 50))
            color = (0, int(220 * (1.0 - value)), 255)
            cv2.rectangle(img, (x0 + 5, height - 25 - bar_h),
                          (x0 + cell_w - 5, height - 25), color, -1)
            cv2.putText(img, f"{config.LIDAR_MAX_RANGE * (1.0 - value):.1f}m",
                        (x0 + 8, height - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (235, 235, 235), 1, cv2.LINE_AA)
        gx = int((goal_sector + 0.5) * cell_w)
        ax = int((float(np.clip(action_sector, 0, n - 1)) + 0.5) * cell_w)
        cv2.line(img, (gx, 0), (gx, 12), (0, 255, 0) if goal_visible else (0, 140, 255), 3)
        cv2.line(img, (ax, height - 20), (ax, height - 10), (0, 255, 255), 3)
        cv2.putText(img, f"dist={distance:.1f}m step={step_count}", (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
        cv2.imshow(_WINDOW, img)
        cv2.waitKey(1)
    except cv2.error:
        config.LIVE_VIEW = False


def close():
    try:
        cv2.destroyWindow(_WINDOW)
    except cv2.error:
        pass
