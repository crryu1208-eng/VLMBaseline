# Rally point (2026-12-01)

Mission candidate 5 ('재집결'): set, suggest and guide to a rally point. In code (`vlmbaseline/spatial/mission.py`
`rally_plan`, `RallyMission`; tool `rally` in `tools.py`, last in the list):

- suggest ('어디서 모이는 게 좋아?'): areas that are not corridors ('복도'), at least the median size (number of
  places), reached from 90 % of the floor's places; of those, the one with the smallest mean walk from every place
  (one Dijkstra from all places of the area). If no point is set yet, the suggested one is set.
- set ('재집결 지점은 사무실로 하자'): an area whose name has the words is taken first ('엘리베이터' -> '엘리베이터
  앞'); otherwise objects of the label, without one the VLM named otherwise (lab_03 O416 '벽').
- go ('재집결하자'): to the place said, else the point set, else the suggested one. The walk is the evacuation
  mission's (`RallyMission(EvacMission)`): '길이 막혔어' closes the place ahead and guides around it, 'no way' when
  nothing is left.

Suggested: library_merged ETRI 열람 공간 (mean 5.1 m); lab_03 엘리베이터 앞 (mean 13.8 m, farthest 31.2 m).

## Code (no model)

`python -m vlmbaseline.spatial.bench_rally`: a trial = a start keyframe and a point set by '<곳>으로 하자', then
'재집결하자'; the simulated user says '길이 막혔어' on half the trials, '그만' on one in ten (60 trials, 3 seeds).

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| suggest = own computation (each area's mean walk, ok flags, choice) | 2/2 | 2/2 | 2/2 |
| goes to the point that was set | 60/60 | 60/60 | 60/60 |
| arrived, or 'no way' when it is really cut off | 60/60 | 60/60 | 60/60 |
| after a block, the walk never gets within 0.9 m of the block point beyond it | 27/28 | 27/27 | 28/28 |
| (stricter, for reference) never in a closed place beyond the block point | 16/28 | 23/27 | 23/28 |

The misses on the 0.9 m line (seed 1 here, three in the run with the model: 28/31) pass 0.68-0.88 m from the block
point; none goes through it. The stricter line also counts walks that go past the block point's line inside a
closed place but 1.0-2.4 m from it, beside it in a wide area (as 'edge' in bench_evac).

## Commands (Qwen3.5-9B, 4-bit)

| | result |
|---|---|
| rally commands (go with / without a place, set, ask where) -> rally with the right mode and place | 24/24 |
| other questions (evacuation, area info, guidance, search) -> no rally | 24/24 |

The mode is checked in code from the words (RALLY_ASK / RALLY_SET / RALLY_GO in `agent.py`), not left to the model.
Unchanged with the tool added: QA 40/40, 32/32; pose 16/16, 11/11, 4/4; search 18/18 (not 12/12); evacuation 12/12
(not 18/18); reconnaissance 18/18 (18/18); dialog 42/42.
