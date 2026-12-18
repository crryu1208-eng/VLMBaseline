# VLMBaseline

Spatial intelligence on a 3D scene graph built by the Hydra realtime pipeline
([hydra-observation-ws](https://github.com/crryu1208-eng/hydra-observation-ws), `realtime` branch):

1. **Augment** the merged scene graph with a VLM: object attributes, states, affordances, room / area
   descriptions, from the keyframe images that saw each node.
2. **Act** on it: answer questions about the space, guide a person to a place or an object, suggest tasks.

The only input is a scene graph export (format v1, [docs/export_format_v1.md](docs/export_format_v1.md)):
spark_dsg graph JSON, mesh, keyframe RGB / depth with poses, camera intrinsics.
Producing and merging scene graphs stays in hydra-observation-ws.

## Layout

    vlmbaseline/scene/    export loader (pure Python + numpy, no spark_dsg), best keyframe views of an object
    vlmbaseline/augment/  VLM descriptions of every object and of floor areas, written into the graph (metadata.vlm)
    vlmbaseline/spatial/  spatial tools (count, nearest, distances, routes, search, turn-by-turn from the user's pose),
                      tool-using QA / guidance agent
    vlmbaseline/live/     live pose: RTAB-Map localization in a saved map -> export frame -> demo (ROS 2 side: bridge.py)
    scripts/              saved map, bag replay and live camera runs (inside the hydra-dev ROS 2 container)
    vlmbaseline/demo/     local web page to try the agent (stdlib http.server, one HTML file)
    vlmbaseline/device/   a user's device: the executor, offline, synced with the demo server (multi-user stage 3)
    vlmbaseline/maps/     map version packages: build, verify, open, blocks carried between versions (stage 4);
                          persistent object ids, decisions, scope carried, incremental augmentation, gate (stage 6)
                          the after-mission flow from uploads to a gated candidate, resumable (stage 7, pipeline.py)
                          checked objects carried, alignment evidence, islands, question bench, report page (stage 8)
    vlmbaseline/sessions/ session bundles: per-task judgement of what was recorded, resumable upload (stage 5)
    vlmbaseline/bench/    VLM benchmark (object naming, descriptions, scene QA)
    docs/                 export format, design notes
    tests/
    data/                 exports, not tracked (symlinks; see data/README.md)

## Setup

    uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'
    ln -s ~/hydra_data/realtime/export/library_merged_01_03_04_yaw015_ov_data data/library_merged
    .venv/bin/python -m pytest -q

## Use

    python -m vlmbaseline.augment.describe_objects data/library_merged      # ~4 s per object (Qwen3.5-9B, 4-bit)
    python -m vlmbaseline.augment.describe_areas data/library_merged       # areas (zones) named by the VLM
    python -m vlmbaseline.augment.write_dsg data/library_merged
    python -m vlmbaseline.spatial.bench_qa Qwen/Qwen3.5-9B                   # QA / guidance benchmark
    python -m vlmbaseline.spatial.bench_pose Qwen/Qwen3.5-9B                 # guidance from the user's pose
    python -m vlmbaseline.spatial.bench_areas Qwen/Qwen3.5-9B                # questions about areas
    python -m vlmbaseline.spatial.bench_dialog Qwen/Qwen3.5-9B               # follow-up questions ('거기까지 어떻게 가?')
    python -m vlmbaseline.spatial.bench_follow                               # guidance while walking (no model, replays the recording)

Try it in a browser (map, set your position / heading by dragging, ask in Korean, see the route; the page keeps the
conversation, so follow-ups like '거기까지 어떻게 가?' work, '새 대화' starts over; after a guidance answer, moving
your position or '걸어 보기' gives turn-by-turn announcements while walking, '음성' speaks them):

    python -m vlmbaseline.demo.server            # http://127.0.0.1:8765 (local only); --no-model for the map only
    # http://127.0.0.1:8765/?scene=lab_03&pose=29.8,-23.0,131&q=여기서 가장 가까운 화분까지 어떻게 가?

The voice is made by the server without network (`pip install -e .[tts]`: Supertonic, code MIT, weights OpenRAIL-M,
ONNX on the CPU, ~1.5 s per new sentence, repeated sentences cached; the ~390 MB model is downloaded once into
~/.cache/supertonic3). Without it, or with `--no-tts`, the page uses the browser's voice.
'말하기' asks by voice: the page records until 1.2 s of quiet and the server recognizes it (Whisper large-v3-turbo,
MIT, on the GPU, ~1.8 GB, ~0.3 s; downloaded once; `--no-stt` turns it off; `python -m vlmbaseline.demo.bench_voice`).
With '실시간 위치' on, the page also says when the position is missing for 3 s (searching the map, signal lost) and
when it is back.
Each server run keeps a session log in outputs/logs/demo_<start>.jsonl (questions, tools called, answers,
announcements and why, position state changes, recognized speech, what the page said); `python -m
vlmbaseline.demo.eventlog` prints the latest as a timeline. `--keep-audio` also keeps the spoken questions, `--no-log`
turns it off.

Live position (the D435i walking with the user, or a recorded session replayed as if live), in the hydra-dev
container with the files copied in (`docker cp vlmbaseline/live hydra-dev:/tmp/vlmlive`, and `scripts/*.sh` into it):

    docker exec hydra-dev bash /tmp/vlmlive/build_map.sh /tmp/vlmlive/map_<scene> <session>/bag...  # saved map
    python -m vlmbaseline.live.align <map_poses.txt> data/<scene> -o outputs/live/<scene>_align.json  # map -> export
    docker exec -e SERVER=http://127.0.0.1:8765 hydra-dev bash /tmp/vlmlive/localize_bag.sh \
        <map.db> <other session>/bag <align.json> /tmp/vlmlive/run     # replay a recording as live
    docker exec -it hydra-dev bash /tmp/vlmlive/live_localize.sh <map.db> <align.json>    # the camera
    python -m vlmbaseline.live.bench_live <run>/poses.jsonl --scene lab_03 [--gt]
    python -m vlmbaseline.live.replay_raw <run>/raw.jsonl --align <align.json> -o p.jsonl [--jump-m 2]  # other settings
    # http://127.0.0.1:8765/?scene=lab_03&live=1 : '실시간 위치' follows the camera; guidance announcements arrive there

A localization far from where odometry carries the user (a look-alike aisle) is not taken at once: the position is
marked uncertain ('위치 확인 중') and the guidance waits (vlmbaseline/live/posecore.py); so is a pose carried by
odometry after odometry was lost, until the map matches again.

Fixed rules (vlmbaseline/spatial/rules.py) answer set commands (evacuate, rally, search, recon) and a few pose
questions ('거기까지 어떻게 가?', '여기서 가장 가까운 X까지 어떻게 가?') before the model is asked; `VLM_RULES=0` turns them off.
The agent benches with a model served by vLLM: `scripts/bench_vllm.sh [served] [processor] [out_dir]`, or with
transformers `scripts/bench_agent.sh <model> <out_dir> [bench ...]`; `python -m vlmbaseline.bench.agent_score <out_dir>...`
prints the table of docs/bench_2026-12-02_small_models.md.

Several users on one map (docs/design_multiuser_server.md, stage 2): each user has an executor (guidance, mission,
announcement queue; vlmbaseline/demo/executor.py) and the server keeps the shared side in one SQLite file (`--state`):
users and devices, assignments with revision and expiry, observations and facts, rally point and blocks, which only
the leader sets or clears. Writes carry a `req_id` and are done at most once. On the field network:

    python -m vlmbaseline.demo.server --host 0.0.0.0 --team-code <code> --state outputs/team.sqlite
    # POST /api/join {name, role, team_code} -> token; /api/report, /api/assign, /api/command ... (api_version 1)
    # the page: http://<server>:8765/?scene=lab_03&live=1&token=<token>; the camera bridge reads VLM_TOKEN

Without `--team-code` the team is open (the laptop demo as before) and only this computer may connect.

Stage 3, the executor on the user's device (vlmbaseline/device): the device keeps its own map copy and device.sqlite
(mission, what is still to send), works offline (fixed rules, guidance, evacuation, '찾음' / '없음'), syncs with the
server (`POST /api/sync`, every item once by `req_id`) and judges assignment time on its monotonic clock. The
localization bridge then posts to the device:

    python -m vlmbaseline.device --server http://<server>:8765 --scene lab_03 --user A --token <token> --state device.sqlite \
        --maps outputs/device_maps

Stage 4, map versions (vlmbaseline/maps): the localization map, its alignment and the scene graph as one package with
hashes; a package whose database and alignment do not pair does not open. The leader publishes or rolls back
(`POST /api/maps/publish {map_version}`, `/api/maps/rollback {to}`, server `--maps outputs/maps`); devices fetch the
current version, switch when no mission runs, and keep the last good one:

    python -m vlmbaseline.maps.package build outputs/maps lab_03-v1 --db outputs/live/maps/lab_03.db \
        --align outputs/live/lab_03_align.json --export data/lab_03 --aug outputs/augmented/lab_03

In code: `Agent(proc, model, SpatialIndex(scene)).ask("여기서 가장 가까운 화분까지 어떻게 가?", pose=(x, y, yaw))`;
without `pose`, guidance needs a start object named in the question.

Results: [docs/bench_2026-11-19.md](docs/bench_2026-11-19.md); live position: [docs/bench_2026-11-24_lab_merge.md](docs/bench_2026-11-24_lab_merge.md),
[docs/bench_2026-11-27_odometry.md](docs/bench_2026-11-27_odometry.md) (round corridor, odometry settings);
missions: [docs/bench_2026-11-30_mission.md](docs/bench_2026-11-30_mission.md) (building search), [docs/bench_2026-11-30_evac.md](docs/bench_2026-11-30_evac.md) (evacuation route with detour), [docs/bench_2026-12-01_recon.md](docs/bench_2026-12-01_recon.md) (area reconnaissance report), [docs/bench_2026-12-01_exits.md](docs/bench_2026-12-01_exits.md) (entrances and passages), [docs/bench_2026-12-01_rally.md](docs/bench_2026-12-01_rally.md) (rally point);
unknown: [docs/bench_2026-12-01_unknown.md](docs/bench_2026-12-01_unknown.md) (what the map does not have);
small models and rules: [docs/bench_2026-12-02_small_models.md](docs/bench_2026-12-02_small_models.md);
several users: [docs/bench_2026-12-14_multiuser_stage2.md](docs/bench_2026-12-14_multiuser_stage2.md),
[docs/bench_2026-12-15_multiuser_stage3.md](docs/bench_2026-12-15_multiuser_stage3.md) (on the device),
[docs/bench_2026-12-15_multiuser_stage4.md](docs/bench_2026-12-15_multiuser_stage4.md) (map versions), [docs/bench_2026-12-15_multiuser_stage5.md](docs/bench_2026-12-15_multiuser_stage5.md) (session bundles, uploads, concurrent recordings, alignment candidates), [docs/bench_2026-12-16_multiuser_stage6.md](docs/bench_2026-12-16_multiuser_stage6.md) (persistent ids, carrying, gate), [docs/bench_2026-12-16_multiuser_stage7.md](docs/bench_2026-12-16_multiuser_stage7.md) (after-mission flow), [docs/bench_2026-12-16_multiuser_stage8.md](docs/bench_2026-12-16_multiuser_stage8.md) (candidate through the gate), [docs/bench_2026-12-16_multiuser_stage9.md](docs/bench_2026-12-16_multiuser_stage9.md) (the leader's check page, publishing; `/check` on the server), [docs/bench_2026-12-18_multiuser_stage10.md](docs/bench_2026-12-18_multiuser_stage10.md) (the flow run from the page; `--flows`), [docs/bench_2026-12-18_multiuser_stage11.md](docs/bench_2026-12-18_multiuser_stage11.md) (areas carried, a work folder per version, stopping the flow), [docs/bench_2026-12-18_multiuser_stage12.md](docs/bench_2026-12-18_multiuser_stage12.md) (decisions not lost, objects gone, VLM suggestions, the flow on a worker computer; `--flow-worker`, `maps/worker.py`), [docs/bench_2026-12-18_multiuser_stage13.md](docs/bench_2026-12-18_multiuser_stage13.md) (fewer false "gone": the base session's own view, objects on doors; every decision request logged and resent).

## Licenses

Deployment constraint: no AGPL code or weights (no Ultralytics / YOLO). Check code, weights and training-data
licenses of every model before adding it. This repository is public: keep data, images and weights out of git.
