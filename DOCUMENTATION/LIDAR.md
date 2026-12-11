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

`lidar.py` parses the point cloud into 21 horizontal sectors and three
elevation bands (upper, center, lower), for 63 normalized closeness values.
This retains more obstacle direction and height information than a single
minimum per wide sector. Each measurement is capped in software at
`LIDAR_MAX_RANGE = 20 m`; a band with no returns is treated as clear to that
cap. A separate nearest range per horizontal sector drives the reward and
LiDAR safety controller.

## Policy observation and learning

The observation is 75 float values:

| Values | Meaning |
| --- | --- |
| 3 | Goal displacement in NED, scaled and clipped |
| 1 | Goal bearing relative to heading |
| 63 | LiDAR closeness, 21 sectors across each of three elevation bands |
| 2 | Heading as sine and cosine |
| 3 | Measured body-frame velocity |
| 3 | Current smoothed action command |

The RecurrentPPO LSTM, TRPO option, three continuous body-frame actions,
altitude hold, and command smoothing remain in place. Training now uses a
progressive goal-distance curriculum, a LiDAR braking/steering shield by
default, smaller PPO updates, and a collision penalty that outweighs the
bounded progress reward. The success/collision tradeoff still needs to be
measured in a new AirSim run. Since the observation shape changed, start a
fresh run; earlier checkpoints are incompatible.

## Limits

The policy receives a 21-by-3 range summary rather than the raw point cloud,
so it still loses fine spatial structure within each band. The configured
sensor looks forward and does not cover the full sphere; sideways or backward
movement can therefore be poorly observed. The 20 m value is a software
processing cap, not a verified AirSim sensor range setting. No new live AirSim
comparison or training result has been measured as part of this code change.
