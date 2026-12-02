# LiDAR-only navigation input

The navigation environment uses the AirSim `LidarSensor1` point cloud as its
only obstacle-perception sensor. Camera capture, U-Net inference, occupancy
pooling, and camera-based safety steering are not part of the environment.
The separate U-Net training/data utilities remain available for independent
experiments, but PPO/TRPO navigation does not import or call them.

## Sensor and processing

`settings.json` configures a 16-channel LiDAR with a 180 degree horizontal
field of view (`-90` to `+90` degrees), a 40 degree vertical field of view,
10 rotations per second, and 100,000 points per second. The sensor is mounted
0.5 m forward and 0.1 m above the vehicle origin with zero rotation, using
`SensorLocalFrame`.

`lidar.py` parses the point cloud and bins points by horizontal bearing into
seven sectors. Each sector contains the closest horizontal range, capped in
software at `LIDAR_MAX_RANGE = 20 m`. A sector with no returns is treated as
clear to that cap. The policy receives each range as normalized closeness:
0 means clear/far and 1 means very close. The reward uses the metric ranges
for its smooth obstacle penalty. The optional deployment shield uses the
previous step's seven closeness values to steer and brake; it remains disabled
by default during training.

## Policy observation and learning

The observation is 19 float values:

| Values | Meaning |
| --- | --- |
| 3 | Goal displacement in NED, scaled and clipped |
| 1 | Goal bearing relative to heading |
| 7 | LiDAR sector closeness, left to right |
| 2 | Heading as sine and cosine |
| 3 | Measured body-frame velocity |
| 3 | Current smoothed action command |

The RecurrentPPO LSTM, TRPO option, three continuous body-frame actions,
reward structure, goal sampling, altitude hold, and command smoothing remain
in place. Only the camera/U-Net features and camera-derived diagnostics were
removed. Since the observation shape changed, start a fresh run; old model
checkpoints trained with the larger camera-plus-LiDAR observation cannot be
resumed with this environment.

## Limits

The policy receives a seven-sector summary rather than the raw point cloud,
so it loses fine spatial and vertical structure. The configured sensor looks
forward and does not cover the full sphere; sideways or backward movement can
therefore be poorly observed. The 20 m value is a software processing cap,
not a verified AirSim sensor range setting. No new live AirSim comparison or
training result has been measured as part of this code change.
