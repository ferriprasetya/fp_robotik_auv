# Marine Life 3D Assets Attribution

* **Asset Pack:** Animated Fish Pack by @Quaternius
* **Source URL:** https://quaternius.com/packs/animatedfish.html
* **License:** CC0 1.0 Universal (Public Domain Dedication) — https://creativecommons.org/publicdomain/zero/1.0/

## Converted Runtime Meshes (`meshes/`)

Converted from the original `.blend` sources using Blender 5.2 LTS (`export_yup=False`, validated geometry, embedded PBR materials, centered at origin with head facing `+X` and dorsal side `+Z` for REP-103 ENU compatibility):

| Runtime Mesh | Source Blend | Polygons | Base Dimensions `(X, Y, Z)` m | Category |
| :--- | :--- | :---: | :---: | :--- |
| `shark.glb` | `Shark.blend` | 328 | `2.50 x 0.93 x 0.82` | Shark (`2.0–3.0 m`) |
| `manta_ray.glb` | `Manta ray.blend` | 368 | `1.74 x 1.25 x 0.17` | Manta ray (`1.0–1.5 m` wingspan) |
| `medium_fish_1.glb` | `Fish1.blend` | 295 | `0.80 x 0.12 x 0.26` | Medium fish (`0.6–1.0 m`) |
| `medium_fish_2.glb` | `Fish2.blend` | 270 | `0.75 x 0.10 x 0.46` | Medium fish (`0.6–1.0 m`) |
| `small_fish.glb` | `Fish3.blend` | 356 | `0.30 x 0.04 x 0.16` | Small fish (`0.2–0.4 m`) |

*Note:* `Whale.blend` and `Dolphin.blend` from the original pack were intentionally excluded because their physical scale is unsuitable for the 7.85 m deep offshore pier inspection zone.
