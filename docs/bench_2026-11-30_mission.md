# Building search mission (2026-11-30)

The first mission run by code (`vlmbaseline/spatial/mission.py`): the model only picks the mission and fills the
blanks (labels, area) with the tool `search_mission`; the steps are fixed in code.

1. Objects of the labels (in the area if one is said), reachable from the user.
2. Visiting order: nearest first, then 2-opt on walking distances (start fixed, open path).
3. For each object: guidance as before (`Follower`), arrival, then '보이면 찾음, 없으면 없음이라고 말해 주세요'.
4. The user's answer, read by code (no model): 찾음 / 없음 / 다음 (skip) / 그만 (end with a report) /
   '몇 개 남았어?' (progress). Walking on more than 4 m without an answer = '확인 안 함'. Any other question goes
   to the agent and the search goes on.
5. Report: '3곳 중 찾음 1, 없음 1, 건너뜀 1. 없던 곳: 소화기(O429).'

The demo server runs it like a guidance (live poses, the hold on a doubtful pose, the page shows '수색 2/5').

## Executor (no model)

`python -m vlmbaseline.spatial.bench_mission`: library_merged and lab_03, 30 trials each, 224 objects. A trial:
a random start keyframe, 1-2 labels (2-8 objects; a third inside one area); a simulated user walks each guided
route (a pose every 0.3 m, 0.15 m noise) and at each arrival says 찾음 / 없음 / 다음 or walks on; one trial per
scene says 그만 half way. A simulated walk on the route, not a recording.

| | result |
|---|---|
| mission ended with a result per object (2 cancelled) | 60/60 |
| results = what the user did (found 120, not found 47, unconfirmed 35, skipped 19) | 60/60 |
| arrival said within 2.5 m | 60/60, median 1.1 m |
| false 'left the route' | 0 |
| planned walk / shortest over all orders (trials up to 7 objects) | 1.00 (median and max) |
| planned walk / nearest first | 0.985 (mean) |
| one update | 0.2 ms (p99 0.2 ms) |

## Commands (Qwen3.5-9B, 4-bit)

`--model Qwen/Qwen3.5-9B`: commands made from the scene's labels and unique area names ('이 층에 있는 X 다
찾아줘', 'X랑 Y 전부 수색해 줘', '<구역>에서 X 다 찾아봐') and questions that are not a mission ('가장 가까운 X까지
어떻게 가?', 'X는 몇 개 있어?'). Right = the objects of the search_mission call are the expected objects.

| | first | + area from the question | + labels from the question, set fixed |
|---|---|---|---|
| mission commands | 16/18 | 16/18 | **18/18** |
| not a mission (no search_mission) | 12/12 | 12/12 | 12/12 |

- First: the model left out the area twice ('사무실에서 상자 다 찾아봐' searched the whole floor). Now the area
  named in the question is filled in by code when the model leaves it out.
- Then '책장' was taken as `cabinet` twice. The set was wrong there: lab_03 has no `bookshelf`; the set matched
  'bookshelf' to `shelf` by substring. Commands are now made from the scene's own labels, and when every label
  name in the question is a label of the scene, the labels are taken from the question.
- End to end through the demo server (lab_03, '소화기 다 찾아줘'): 3 objects, walk 46 m, 찾았어 / 몇 개 남았어? /
  없어요 / a question in between (answered by the agent, 5.6 s) / 다음 -> report. Answers to the mission take 0.0 s.

Known: the model's own answer to the command says '3곳의 소화기를 찾았습니다' (should be 'to search'); the
spoken plan sentence is the mission's own. Not yet walked for real.
