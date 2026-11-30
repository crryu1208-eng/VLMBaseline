# Round corridor: a dark mapping walk, and the live odometry settings (2026-11-26 .. 27)

The 2026-11-24 walk put poses off the floor in the round corridor (the loop of areas 8-13 in lab_03, past area 7
'원형 복도'). Two tries: map that part with a walk of its own (2026-11-26), then change the live odometry settings
(2026-11-27). The map did not help; the settings did, and are now in `scripts/live_localize.sh` (5ab96a3).

## 1. Mapping walk of the round corridor (2026-11-26)

Walk `vlm_walks/20261126_174550_lab_03`, 139 s around the loop, in the evening (dark). `build_map.sh` with the
lab_03 bag and this walk (lab_03r): 798 nodes, 2 maps, 81 loop closures; 370 of 757 exported nodes matched to export
keyframes. The walk's own odometry was poor: feature quality median 93 (the 2026-11-24 day walk: 160), 50 odometry
resets, no loop closure inside the loop.

Replays as live (`bench_live`; the lab_03 map column as in bench_2026-11-24_lab_merge.md; on the floor = distance to the nearest walkable place):

| walk | lab_03 map | lab_03 + 11-26 walk map |
|---|---|---|
| lab_03 (error vs export keyframes, median / 90% / max) | 0.03 / 0.16 / 0.89 m | 0.02 / 0.24 / 0.44 m |
| lab_02 (on the floor, median / 90% / max; jumps > 1 m) | 0.29 / 0.48 / 0.77 m; 0 | 0.26 / 0.44 / 0.60 m; 0 |
| camera walk 2026-11-22 (on the floor) | 0.27 / 0.49 / 0.56 m | 0.30 / 0.48 / 0.60 m |
| walk 2026-11-24 (on the floor; localized) | 0.35 / 2.64 / 8.35 m; 556/690 | 0.32 / 1.33 / 6.68 m; 562/690 |
| walk 2026-11-24, loop part: poses > 1 m off the floor | 42/254 | 51/253 |

The other walks are not worse in the merged map, but the loop is not better: the map matched there 6 times in both
maps, so the poses in the loop are carried by odometry. Kept: lab_03 map. A mapping walk wants daylight or lights on.

## 2. Live odometry settings (2026-11-27)

The live pipeline (imu_filter_madgwick, rgbd_odometry, rtabmap localization in the lab_03 map, bridge.py) with the
bag played instead of the camera at real-time speed: color + aligned depth + IMU + tf_static, the recorded odometry
and /tf left out. Scored on the loop part (x > 13 m in the export frame): poses more than 1 m off the floor, the 90th
percentile of that distance, odometry resets.

| settings | day 11-24: resets | off > 1 m | off 90% | dark 11-26: resets | off > 1 m | off 90% |
|---|---|---|---|---|---|---|
| live until now: Vis/MaxFeatures 600, OdomF2M/MaxSize 1200 | 44 | 149/252 | 2.72 m | 48 | 80/120 | 5.04 m |
| rtabmap defaults: 1000 / 2000 | | | | 30 | 93/118 | 4.41 m |
| **spread**: 1000 / 2000, GFTT/MinDistance 5, GFTT/QualityLevel 0.0001, Vis/GridRows 3, Vis/GridCols 4 | 24 | **0/242** | **0.03 m** | 17 | 12/124 | 0.92 m |
| spread + Vis/MinInliers 15 | 19 | 14/262 | 0.70 m | 6; again 4 | 26/124; 30/125 | 1.17; 1.39 m |
| spread + Vis/MinInliers 12 | 15 | 19/255 | 0.88 m | 1; again 1 | 0/127; 7/126 | 0.08; 0.59 m |
| 1000 / 2000, optical flow (Vis/CorType 1) | | | | 32 | 0/121 | 0.61 m |
| live, frame to frame (Odom/Strategy 1) | | | | 47 | 17/113 | 1.71 m |

- The live settings, not a missing map, put the 2026-11-24 poses off the floor: too few features, bunched where the
  texture is, fail in the plain corridor. Spread over a 3x4 grid they hold.
- Taken: spread, with Vis/MinInliers left at 20. Best by day and no lower bar for a wrong match; a lower MinInliers
  helps in the dark but lets poses off the floor by day. Runs of the same settings differ (the repeats above), so
  small differences in the dark are noise.
- Odometry update ~26 ms per frame (p90 ~30 ms), within 66 ms at 15 fps, plugged in. On battery odometry was ~2x
  slower before: check on a real walk.
- No setting matched the map inside the loop on the dark walk (the map is from daylight).

Pitfall in this kind of test: stopping `ros2 run` does not stop the node it started. Leftover rgbd_odometry nodes on
the same ROS domain published their own odometry into the next run; stop whole process groups and check that no
node is left after each run.

Still to do: a walk around the loop by day with the new settings, on battery.
