"""
Processing for the AirSim LiDAR sensor ("LidarSensor1" in settings.json):
raw point cloud -> 3 x 21 elevation/azimuth minimum-range grid -> normalized
closeness features. This is the navigation policy's sole obstacle-perception
input. A separate horizontal minimum is retained for braking and reward logic.
"""

import numpy as np

import config

_SECTOR_POS_CACHE = {}


def parse_point_cloud(raw_point_cloud) -> np.ndarray:
    """
    raw_point_cloud: AirSim LidarData.point_cloud, a flat list of floats
    [x0,y0,z0, x1,y1,z1, ...] in the sensor's local (body-aligned, since the
    sensor has zero rotation offset in settings.json) frame: x=forward,
    y=right, z=down. Returns an (N,3) float32 array, possibly empty if
    nothing was returned this step (e.g. everything is out of range).
    """
    pts = np.asarray(raw_point_cloud, dtype=np.float32)
    if pts.size < 3:
        return np.zeros((0, 3), dtype=np.float32)
    return pts.reshape(-1, 3)


def sector_range_grid(points: np.ndarray, num_sectors: int = None,
                      hfov_deg: float = None, max_range: float = None) -> np.ndarray:
    """
    Return minimum horizontal range for each elevation band and azimuth
    sector. The three elevation bands are upper, center, and lower relative
    to the vehicle. Missing returns are filled with max_range.
    """
    num_sectors = num_sectors or config.LIDAR_NUM_SECTORS
    hfov_deg = hfov_deg if hfov_deg is not None else config.LIDAR_HFOV_DEG
    max_range = max_range if max_range is not None else config.LIDAR_MAX_RANGE

    bands = config.LIDAR_VERTICAL_BANDS
    ranges = np.full((bands, num_sectors), max_range, dtype=np.float32)
    if points.shape[0] == 0:
        return ranges

    x, y = points[:, 0], points[:, 1]
    z = points[:, 2]
    horiz_range = np.sqrt(x ** 2 + y ** 2)
    bearing_deg = np.degrees(np.arctan2(y, x))  # 0 = straight ahead, + = right
    elevation_deg = np.degrees(np.arctan2(z, np.maximum(horiz_range, 1e-6)))

    half_fov = hfov_deg / 2.0
    in_fov = ((bearing_deg >= -half_fov) & (bearing_deg <= half_fov)
              & (elevation_deg >= -config.LIDAR_VERTICAL_FOV_DEG)
              & (elevation_deg <= config.LIDAR_VERTICAL_FOV_DEG)
              & (horiz_range > 0.05))
    if not np.any(in_fov):
        return ranges

    bearing_deg = bearing_deg[in_fov]
    elevation_deg = elevation_deg[in_fov]
    horiz_range = np.clip(horiz_range[in_fov], 0.0, max_range)

    sector_idx = np.floor((bearing_deg + half_fov) * num_sectors / hfov_deg).astype(int)
    sector_idx = np.clip(sector_idx, 0, num_sectors - 1)
    split = config.LIDAR_VERTICAL_SPLIT_DEG
    band_idx = np.where(elevation_deg < -split, 0,
                        np.where(elevation_deg > split, bands - 1, 1))
    np.minimum.at(ranges, (band_idx, sector_idx), horiz_range)
    return ranges


def sector_ranges(points: np.ndarray, num_sectors: int = None,
                  hfov_deg: float = None, max_range: float = None) -> np.ndarray:
    """Return the nearest range per horizontal sector across all heights."""
    return sector_range_grid(points, num_sectors, hfov_deg, max_range).min(axis=0)


def closeness_from_ranges(ranges_m: np.ndarray, max_range: float = None) -> np.ndarray:
    """Converts per-sector meter ranges into a [0,1] 'closeness' value
    (0 = clear/far, 1 = right on top of something), matching the semantic
    closeness value used by the LiDAR-only policy and safety shield."""
    max_range = max_range if max_range is not None else config.LIDAR_MAX_RANGE
    return 1.0 - np.clip(ranges_m / max_range, 0.0, 1.0)


def steer_from_closeness(closeness: np.ndarray):
    """
    Returns (steer_lr,
    danger) from the per-sector closeness values alone.
        steer_lr: in [-1,1], positive = steer right (danger weighted left).
        danger:   in [0,1], how close the nearest ranged obstacle is.
    """
    n = closeness.shape[0]
    if n == 0:
        return 0.0, 0.0

    sector_pos = _SECTOR_POS_CACHE.get(n)
    if sector_pos is None:
        sector_pos = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        _SECTOR_POS_CACHE[n] = sector_pos

    danger = float(closeness.max())
    weight = float(closeness.sum()) + 1e-6
    bearing = float((closeness * sector_pos).sum() / weight)  # weighted toward the closest danger
    steer_lr = -bearing
    return steer_lr, danger


def frontal_and_global_range(ranges_m: np.ndarray, max_range: float = None):
    """
    Returns ranges in real meters:
    returns (front_min_m, global_min_m) -- the minimum range in the central
    (frontal) third of the sectors, and over all sectors.
    """
    max_range = max_range if max_range is not None else config.LIDAR_MAX_RANGE
    n = ranges_m.shape[0]
    if n == 0:
        return max_range, max_range

    span = max(1, n // 3)
    mid = n // 2
    lo = max(0, mid - span // 2)
    hi = min(n, lo + span)
    front_min = float(ranges_m[lo:hi].min()) if hi > lo else max_range
    global_min = float(ranges_m.min())
    return front_min, global_min
