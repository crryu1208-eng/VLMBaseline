# Area reconnaissance mission (2026-12-01)

The third mission run by code (`vlmbaseline/spatial/mission.py`, `ReconMission`): visit areas and report. The model
only starts it with the tool `recon_mission` (areas when the user names them, none = every area of the floor);
the steps and the report are code.

1. Areas: the ones named (names or ids), or every area of the floor (up to 15).
2. Visiting order: each area by its place nearest the area's middle, nearest first then 2-opt (as the search).
3. For each area: guidance as before (`Follower(area=...)`; already inside = arrived), then the facts of the area
   from the map: exits (door, glass door, elevator, stairs; not one the VLM named otherwise), safety equipment
   (fire extinguisher, fire alarm, ...), the three most common other objects, and objects whose seen state calls
   for an action (`tools.action_of`, the same rule as `inventory`).
4. The user's words, read by code: '특이사항, ...' (or '이상 있음 / 보고 / 메모 ...') records a note word for word
   (several allowed); '이상 없음' / '확인 완료' -> next; '다음' -> next (skipped, or 'note' when notes were given);
   '그만'; '몇 개 남았어?'. Walking on more than 6 m without a word = '확인 안 함'. Questions go to the agent.
5. End: '정찰을 마쳤습니다. 2개 구역 중 이상 없음 1, 특이사항 1. 특이사항: 원형 복도 - 문 하나가 열려 있음. 지도상
   점검이 필요한 물체 4개.' The written report (`report()['text']`, shown in the page's chat) has one line per area:
   result, facts, notes.

The report is made from the map, so nothing in it is invented by a model; the user's notes are the only new facts.

Also in this change: the answer to a mission command is written by code from the tool result (the model's own
answer to a search command said '3곳의 소화기를 찾았습니다' before the search started). Now: '소화기 3곳을
수색합니다. 걷는 거리는 약 33 m입니다.', '유리문(O390)으로 대피합니다. ...', '2개 구역을 정찰합니다: 원형 복도,
사무실. ...'.

## Executor (no model)

`python -m vlmbaseline.spatial.bench_recon`: library_merged and lab_03, 30 trials each. A trial: a random start
keyframe and 2-4 named areas (one trial in five: every area); a simulated user walks each route (a pose every 0.3 m,
0.15 m noise) and in each area says '이상 없음', gives 1-2 notes then '다음' or '이상 없음', says '다음', or walks
on. One trial per scene says '그만' half way. A simulated walk, not a recording.

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| areas visited | 271 | 278 | 274 |
| mission ended with a result per area (1 cancelled per scene) | 60/60 | 60/60 | 60/60 |
| results = what the user did, notes word for word | 60/60 | 60/60 | 60/60 |
| arrival inside the area (or within 2.5 m) | 60/60 | 60/60 | 60/60 |
| objects named in the facts that are not in that area (invented) | 0 | 0 | 0 |
| exits and safety equipment of the area not named (missed), of those named | 0 of 351 | 0 of 299 | 0 of 288 |
| written report: one line per area, in order, with its notes | 60/60 | 60/60 | 60/60 |
| false 'left the route' | 0 | 0 | 0 |
| planned walk / shortest over all orders (up to 7 areas), median / max | 1.00 / 1.06 | 1.00 / 1.00 | 1.00 / 1.20 |

The order is by one place per area while the guidance goes to the nearest place of the area, so the order can be
up to 20 % longer than the best one.

## Commands (Qwen3.5-9B, 4-bit)

Commands with area names ('<구역> 정찰하고 보고해.', '<구역> 둘러보고 이상 있는지 보고해 줘.', '<A>랑 <B> 정찰하고
보고해 줘.', '이 층 전체 정찰해.') and questions that are not one ('<구역>는 어떤 곳이야?', '여기서 <구역>까지 어떻게
가?', '<X> 다 찾아줘.'). Right = the areas of the recon_mission call are the expected areas. (The '<A>랑' commands
were written without the Korean particle rule: '공간랑' for '공간이랑'.)

| | result |
|---|---|
| reconnaissance commands | 18/18 |
| not a reconnaissance (no recon_mission) | 18/18 |

The areas are taken from the question in code (the area names in it, else the model's areas only when they are
in the question, else the whole floor).

Earlier benchmarks again (one more tool and rule in the prompt): QA 40/40 and 32/32; pose guide 16/16, around
11/11, no pose 4/4; dialog 41/42 ('다른 거는 없어?' after the nearest lamp: listed all lamps, not another one);
search commands 18/18, not 12/12; evacuation commands 12/12, not 18/18; the search and evacuation executors as before.

End to end through the demo server (lab_03): '원형 복도랑 사무실 정찰하고 보고해.' (7.0 s) -> walk -> the facts of
원형 복도 -> '특이사항, 문 하나가 열려 있음' (0.0 s) -> '여기 소화기 몇 개 있어?' (agent, 4.8 s; it counted the
whole floor, not the area) -> '다음' -> walk -> 사무실 -> '이상 없음' -> the summary and the written report. Found
there: after a note, '다음' said '원형 복도는 넘어갑니다' (the record was right, 'note'); now it says '특이사항을
기록했습니다'.

Not yet walked for real.
