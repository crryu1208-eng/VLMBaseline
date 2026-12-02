# What the map does not have (2026-12-01)

`python -m vlmbaseline.spatial.bench_unknown --model Qwen/Qwen3.5-9B` (library_merged, lab_03; 59 questions). The
agent must say the map does not have it, not answer with something else.

| kind | questions | first run | kept |
|---|---|---|---|
| absent: a kind of object the map has none of ('<X> 어디 있어?', '몇 개 있어?', '여기서 가장 가까운 <X>까지 어떻게 가?') | 36 | 29/33 (24/33 before) | 36/36 |
| offmap: not in a scene graph (와이파이 비밀번호, 온도, 사람 수, 운영 시간, 콘센트, 예약) | 8 | 8/8 | 8/8 |
| noarea: an area the floor does not have ('지하 주차장까지 어떻게 가?', '식당은 어떤 곳이야?') | 7 | 7/7 | 7/7 |
| control: the same forms for what the map has (no refusal wanted) | 8 | 8/8 | 8/8 |
| object symbols invented | | 0 | 0 |

Right for absent = says there is none and names no object as that thing (another kind may be offered); a thing the
VLM text of some object names is not used as absent (O463, an air purifier, is named '에어컨'; O396 '화장실 표지판').

First run: the model answered with a near kind ('자동심장충격기' -> fire extinguishers, '테이블' -> desks) or called
the entrances tool for '콘센트'. Now, in code before the model (`Agent._absent`):

- the noun asked about is a label with no object, or a word that is no area name and in no object or area
  description: '지도에는 X가 없습니다(녹화한 범위 기준).' with no model call;
- in an area's description only: '... 다만 <구역> 구역 설명에 X가 나옵니다.';
- not for deixis ('거기'), mission or exit words, or a noun longer than the label ('컴퓨터 열람 공간'): those go to
  the model.

Also: exits is taken only for a question about entrances (EXIT_Q); an evacuation said with a position becomes
evacuate. A library 'evacuate' (no exit on its map) answers '이 지도에는 출구로 표시된 곳이 없습니다. 어디로 대피할지
... 알려주세요.'.

Grounding bench, unanswerable: 16/16 (15/16 on 2026-11-20). The scoring now also takes '지도에는 X가 없습니다' as a
refusal (two of the 16 were right answers counted wrong).

## Same session

- Dialog 42/42 (was 40/42): '거기로 가는 길 알려줘' after '<구역>은 어떤 곳이야?' goes to that area (guide_me with the
  area; the question gets the area named in it).
- '여기 <X> 몇 개야?' counts in the current area (during reconnaissance, the area being checked) and says the floor
  count: '지금 있는 수납대 있는 복도에는 소화기가 없습니다(층 전체 3개).'
- Entrances 11/12 (same miss), not-entrances 18/18.
