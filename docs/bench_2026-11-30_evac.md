# Evacuation route mission (2026-11-30)

The second mission run by code (`vlmbaseline/spatial/mission.py`, `EvacMission`): evacuation or casualty
evacuation to the nearest exit, and a detour when the user says the way is blocked. The model only starts it with
the tool `evacuate` (goal only when the user names one); the steps are code.

1. Goals: the map's exits (objects `elevator`, `glass door`, stairs; areas whose name or kind says 출입구 / 로비 /
   계단 / 엘리베이터). An exit object the VLM named otherwise is left out (lab_03 O416, an 'elevator' named '벽').
   Or the goal the user names (label, symbol or area name).
2. The nearest goal by walking, guided as before (`Follower`).
3. The user's words, read by code (no model): '길이 막혔어' / '못 지나가' / '잠겼어' / '다른 길로 가자' -> the passage
   ahead is closed and the route re-planned (maybe to another goal); '다른 출구로 가자' -> this goal left out;
   '얼마나 남았어?'; '그만'. Other questions go to the agent and the guidance goes on.
4. Closing a passage: the route point 1.5 m ahead of the user, and the places within 1.5 m (walking) of it, except
   the user's own place. They stay closed for the rest of the mission.
5. No reachable goal left: '막히지 않은 길로 갈 수 있는 대피 지점이 없습니다. 주변 사람에게 도움을 요청하세요.'
6. End: '도착했습니다 ... 대피 안내를 마칩니다. 걸은 거리 약 15.5 m, 막힌 곳 1곳을 피했습니다.'

Straightened legs near a block: the place path goes round the closed places, but the legs said to the user are
straightened (short legs merged, gentle bends removed) and could cut across the block. When a leg passes within
0.9 m of a block point, the route is made with finer legs (`Follower(avoid=...)`, `nav.legs` arguments). Without
this, 14 of 53 walks went past a block point; with it, none.

## Executor (no model)

`python -m vlmbaseline.spatial.bench_evac`: library_merged (no exits on its map: 2 named areas as goals) and
lab_03 (its exits), 40 trials each. A trial: a random start keyframe at least 8 m from the nearest goal; a simulated
user walks the guided route (a pose every 0.3 m, 0.15 m noise); on 25-60 % of the way says '길이 막혔어' (once or
twice) or '다른 출구로 가자', or nothing; then walks the new route to the end. A simulated walk, not a recording.

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| goal = the nearest by walking (at start and after each re-plan; own Dijkstra over all goals) | 80/80 | 80/80 | 80/80 |
| arrived within 2.5 m, or 'no way' | 80/80 | 80/80 | 80/80 |
| 'no way', and really no goal reachable | 8 (8 right) | 11 (11 right) | 12 (12 right) |
| walks with a block that did not go past the block point (0.9 m) | 54/54 | 42/42 | 49/49 |
| of these, passing along the edge of the closed places (open room) | 5 | 7 | 6 |
| false 'left the route' | 0 | 0 | 0 |
| walk / first plan, trials with a block that arrived | 1.83 | 1.76 | 1.84 |
| one answer to '막혔어' (close + re-plan) | 3 ms (max 6 ms) | 3 ms | 3 ms |

'No way' happens when the start is in a room with one door (lab_03 사무실): closing the door leaves no way out.

## Commands (Qwen3.5-9B, 4-bit)

`--model Qwen/Qwen3.5-9B`: evacuation commands ('비상 상황이야. 가장 가까운 출구로 대피시켜 줘.', '환자 후송해야
해. 엘리베이터까지 데려가 줘.', '<구역>으로 대피하자.') and questions that are not one (guidance, search, count).
Right = the goals of the evacuate call are the expected goals.

| | first | + names read at the start of a word |
|---|---|---|
| evacuation commands | 11/12 | **12/12** |
| not an evacuation (no evacuate) | 18/18 | 18/18 |

- The goal is taken from the question in code: an area named in it, else the labels whose Korean names are in it,
  else the model's goal only when its words are in the question ('로비'), else none (= the nearest exit; a goal
  such as 'exit' is no label here).
- The miss: '부상자 후송해야 해' read '상자' (box) inside '부상자'. Korean names are now matched only at the start of
  a word (also for search_mission).

Earlier benchmarks again (the prompt has one more tool and rule): QA 40/40 and 32/32; pose guide 16/16, around
11/11, no pose 4/4; dialog 41/42 (the miss now '다른 거는 없어?' after the nearest desk: listed things around instead
of another desk; the earlier lab_03 printer miss passed); search mission commands 18/18, not 12/12.
Pose guide was 15/16 twice before a fix: '가장 가까운 상자까지' answered without the goal symbol, also after being
asked once more. Now the goal is said by code in that case ('목적지는 상자(O395)입니다. ...').

End to end through the demo server (lab_03): '부상자 후송해야 해. 가장 가까운 출구로 안내해 줘.' -> 유리문(O390),
15 m (5.2 s) -> walk -> '앞이 막혔어' -> '막힌 곳을 피해 다시 안내합니다. 약 2 m 더 걷습니다. ...' (0.0 s) ->
'얼마나 남았어?' (0.0 s) -> '내 왼쪽에 뭐 있어?' (agent, 4.6 s) -> walk -> arrival and the summary.

Not yet walked for real.
