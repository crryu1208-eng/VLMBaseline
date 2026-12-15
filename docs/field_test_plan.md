# Field test: real walk, real voice, on battery (plan, 2026-12-02)

So far every mission was checked on replayed walks or simulated walking, and voice only with synthetic speech
(docs/bench_2026-11-19.md). The two real walks were short: 65 s on battery on 11-22 with no question asked, and
on 11-24 (plugged in) the pose was off the map for about 2 minutes and 7.2 m off just before it came back.
The settings changed on 11-27 (docs/bench_2026-11-27_odometry.md) have not been walked yet, and not on battery.
This test runs everything together on one laptop with the network off: camera, pose, model, voice in, voice out.

## Tools

| what | where |
|---|---|
| start the camera, pose and demo server; keep the walk (poses, logs, bag) | `bash scripts/walk_test.sh lab_03` |
| battery %, charger, CPU / GPU temperature, GPU watts every 10 s into the session log | demo server, `--sys-every` (demo/sysmon.py) |
| floor marks: stand on a taped mark, press 기준점 on the page, give its name | page button -> `mark` events |
| spoken questions kept to check recognition later | demo server `--keep-audio` |
| the report | `python -m vlmbaseline.live.walk_report --walk ~/hydra_data/vlm_walks/<run> --sheet walk.csv` |
| after filling the sheet by hand | `python -m vlmbaseline.live.walk_report --scored walk.csv` |

Start the demo server yourself before walk_test.sh to keep the voices:
`HF_HUB_OFFLINE=1 .venv/bin/python -m vlmbaseline.demo.server --keep-audio` (walk_test.sh then uses it).

## Before

- No other camera session running (walk_test.sh checks), laptop charged, charger unplugged, network off.
- Tape 4 floor marks on the round corridor of lab_03 (A at the start, B-D spread around the loop, at least one
  in the plain stretch where the pose was lost on 11-24). Same name each time you stand on the same mark.
- Open `http://127.0.0.1:8765/?scene=lab_03&live=1` on the laptop carried while walking; voice on.

## Runs

| # | run | what to say / do | checks |
|---|---|---|---|
| 1 | loop by day, clockwise, ~5 min | press 기준점 at A, B, C, D, A | trusted share, recovery, mark spread, odometry time on battery |
| 2 | same loop, the other way | same | the same, the other way |
| 3 | dark corridor (lights off where safe) | same | how long until the pose comes back; what is said while held |
| 4 | evacuation | '여기서 가장 가까운 출구로 대피하자', walk; halfway '앞이 막혔어요'; follow the new way | arrives; block handled; no wrong turn |
| 5 | search | '이 층 소화기 다 찾아줘', walk with it, '찾음' / '다음' | all visited, in order |
| 6 | recon and rally | '원형 복도 정찰해 줘' ... '특이사항 문이 잠겨 있음' ... '보고해'; '재집결 지점 정해 줘', '거기로 가자' | report says what was found and what was said; arrives |
| 7 | questions, 3 speakers | each: 10 questions from the list below, normal voice, then near a noise (fan, talking) | heard_ok, intent_ok, target_ok |
| 8 | stop and cancel | '그만' during each mission; ask while the pose is held | always stops; held answer, no guidance from a doubtful pose |
| 9 | battery run | runs 1-8 back to back until 20 % or the planned operating time | battery % per hour, max temperature, odometry time at the end vs the start |

Questions for run 7 (mix them; say them in your own words too): 여기가 어디야 / 제일 가까운 출구 어디야 /
소화기 몇 개 있어 / 화장실 어떻게 가 / 사무실로 데려다 줘 / 왼쪽에 뭐 있어 / 엘리베이터 있어 /
지하 주차장 어떻게 가 (not on the map) / 얼마나 남았어 / 그만.

## After

1. `python -m vlmbaseline.live.walk_report --walk ~/hydra_data/vlm_walks/<run> --sheet walk.csv -o walk.json`
2. Fill walk.csv while listening to the kept voices (outputs/logs/demo_<start>_audio/): for each question what was
   really said and heard_ok / intent_ok / target_ok (y/n); for each guidance sentence, wrong=y if it sent the
   walker the wrong way or said 'arrived' too early.
3. `python -m vlmbaseline.live.walk_report --scored walk.csv`, and write the results in a docs/bench_<date>_walk.md.
   Keep walk.csv and the audio in outputs/ (not in the repository: they are people's voices).

## Bars (proposed; to agree before the walk)

| | bar |
|---|---|
| trusted pose share (day loop) | >= 90 % |
| time until a lost / doubtful pose comes back | median <= 5 s, max <= 15 s |
| floor mark spread (same mark, trusted visits) | <= 1 m |
| guidance from a doubtful pose; wrong turn or early 'arrived' | 0 |
| odometry time per frame on battery | p90 <= 66 ms (15 fps) |
| recognition / intent / target | >= 85 % / >= 90 % / >= 90 % |
| end of speech to answer | p90 <= 5 s |
| battery | to be set: the planned operating time |

Not covered here: other buildings and people new to the system (Codex item 4), and scoring by people other than
the developer (item 5).

## Readiness check and rehearsal (2026-12-14)

The walk itself needs a person; this checks everything else on the laptop.

| check | result |
|---|---|
| D435i on USB | seen (`lsusb`: Intel RealSense D435i) |
| hydra-dev container | was stopped (exited 6 days before); started with `docker start hydra-dev` |
| saved map and alignment for lab_03 | `outputs/live/maps/lab_03.db`, `outputs/live/lab_03_align.json` present |
| battery | 96 %, charger plugged in (unplug before the runs) |
| last real walk | 2026-11-26 (`~/hydra_data/vlm_walks/20261126_174550_lab_03`); none since the 11-27 settings |

Rehearsal: the 11-26 walk replayed as live (`localize_bag.sh`, rate 1.0) into a demo server started with
`--no-model --no-stt --no-tts` (the GPU was busy with benches), then `walk_report` on the session log.

- The whole chain ran: bag -> RTAB-Map localization -> bridge -> demo server -> session log -> report.
  272/276 poses localized, first fix 2.0 s, one 2.0 s 'searching' stretch (recovered), 1 jump over 1 m,
  trusted share 99.1 %. `bench_live`: guidance trials arrived 40/40, 2 false reroutes.
- These numbers are from the recorded odometry of 11-26, not from a live camera on battery: they check the tools,
  not the bars above.
- Found and fixed: the battery / heat log (`demo/sysmon.py`) started a new nvidia-smi every 10 s, and the first
  reading of a waking GPU is wrong (752 W and 7 % logged on a 115 W GPU, every third sample). It now keeps one
  nvidia-smi running and drops its first line (the same fix as `bench/resmon.py` on 12-03). Checked: 34 -> 12 W idle.
- Worth watching on the walk: the CPU package reached 100 °C during the replay while other jobs ran. On battery,
  with the model on the same laptop, note throttling in the report (`cpu_c_max`).

Left for the person on the walk: runs 1-9 above, the sheet, and agreeing the bars.
