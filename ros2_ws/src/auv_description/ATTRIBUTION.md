# Third-party assets

## BlueROV2 Heavy visual meshes

- Source: <https://github.com/HonuRobotics/bluerobotics_models>
- Branch: `lyrical`
- Copyright: Copyright 2026 Honu Robotics
- License: Apache License 2.0 (see `meshes/licenses/LICENSE-HonuRobotics.txt`)
- Notice: see `meshes/licenses/NOTICE-HonuRobotics.txt`

Files copied into `meshes/bluerov2_heavy/`:

| File | Source path |
| --- | --- |
| `bluerov2_heavy_chassis_visual.glb` | `bluerobotics_parts/models/bluerov2_heavy_chassis/` |
| `t200_thruster_visual.glb` | `bluerobotics_parts/models/t200_thruster/` |
| `t200_prop_cw_visual.glb` | `bluerobotics_parts/models/t200_prop_cw/` |
| `t200_prop_ccw_visual.glb` | `bluerobotics_parts/models/t200_prop_ccw/` |

The meshes are used for visual geometry only. Mass, inertia, buoyancy volume,
thruster layout, and sensor poses come from this repository's contracts, not
from the upstream model.
