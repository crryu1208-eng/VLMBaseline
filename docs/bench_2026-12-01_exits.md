# Entrances and passages (2026-12-01)

Mission candidate 4 ('이 층 진입로와 탈출로 알려줘'): one question, no walk, so a tool (`exits`,
`vlmbaseline/spatial/exits.py`) and no executor. Everything from the map, in code:

- exits: door, glass door, elevator, stairs (not one the VLM named otherwise: lab_03 O416 '벽'), by area, with the
  state seen when the scene was recorded (열림 / 닫힘 / 모름) and the areas each one joins (the areas of the graph
  places within 1.5 m of it);
- open doors and the areas they join; passages between areas (neighbouring areas);
- with the user's position, the three nearest exits by walking (the evacuation goals);
- the answer sentence (`summary`), written in code, so the numbers said are the numbers counted. The agent answers
  with it (`Agent._mission_answer`).

lab_03: '이 층의 출입구는 문 22, 유리문 1, 엘리베이터 2, 모두 25곳입니다(닫힘 19, 열림 3, 상태 모름 3). 열린 문은
3곳입니다(문(O386): 화살표 표지판이 있는 복도 - 문과 화면이 있는 복도; ...). 구역 사이 통로는 14곳입니다. 지금
위치에서 가까운 탈출 지점은 엘리베이터 앞 (지금 있는 곳), 엘리베이터(O393) 2.2 m, ...'. library_merged has no
door on its map: '이 층의 지도에는 문·유리문·엘리베이터가 없습니다. 구역 사이 통로는 14곳입니다. ...'.

## Tool (no model)

`python -m vlmbaseline.spatial.bench_exits`: the floor from 5 start poses and every area once, per scene (32
cases), checked against the scene with its own plain rule:

| | result |
|---|---|
| every exit listed once, nothing else | 32/32 |
| each state = the recorded state; open doors = those recorded 열림 | 32/32 |
| each exit joins its own area; one joining two areas sits between neighbouring areas | 32/32 |
| numbers in the summary (total, each kind, open, passages) = the counts | 32/32 |
| nearest exits = the evacuation plan's order | 32/32 |

## Questions (Qwen3.5-9B, 4-bit)

Questions about entrances ('이 층 진입로와 탈출로 알려줘', '출입구 어디 어디 있어?', '열린 문 있어?', '이 층에 나가는
문이 몇 개야?', '<구역> 출입구 알려줘.', '<구역>에서 나가는 문 어디 있어?') and questions that are not ('가장 가까운
출구로 대피하자.', '<구역> 정찰하고 보고해.', '<X> 어디 있어?'). Right = exits called for the expected area (or the
floor) and the answer is its summary.

| prompt | entrance questions | not entrances | QA | dialog | pose no-pose |
|---|---|---|---|---|---|
| tool in the middle of the list + one rule line | 12/12 | 18/18 | 39/40 | 40/42 | 4/4 |
| tool in the middle, no rule line | 9/12 | 15/18 | 39/40 | 41/42 | 2/4 |
| **tool last in the list + the rule line (kept)** | 11/12 | 18/18 | 40/40 | 40/42 | 4/4 |

- With every tool added the model's choices move a little on other questions; the rule line is kept, and the tool
  is put last so the order of the earlier tools stays as it was.
- The miss: '화살표 표지판이 있는 복도 출입구 알려줘.' answered from other tools without exits (a list of doors with
  symbols, not the summary).
- Dialog 40/42: both misses are '거기로 가는 길 알려줘' after '<구역>은 어떤 곳이야?' (area_go 4/6; 5/6-6/6 in
  earlier runs). One of them answered with the text of a tool call when the tool steps ran out; the last turn is now
  generated without tools and a left-over tool call is cut ('도구 결과로 답을 만들지 못했습니다. 다시 물어봐
  주세요.'), so a call is never said as an answer.
- Missions unchanged: search 18/18, evacuation 12/12, reconnaissance 18/18 (not-a-mission all right); QA 32/32
  natural; pose guide 16/16, around 11/11.
