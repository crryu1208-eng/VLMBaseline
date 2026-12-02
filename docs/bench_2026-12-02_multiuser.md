# Several users on one map, step 1: live sharing (2026-12-02)

Goal: several users in the same space each do their own task in real time, and what one learns (a blocked passage,
a target checked, a note, the rally point, where they are) reaches the others at once and the same for everyone.
Step 1 of the plan in the work doc ('여러 사용자 공유 설계'): sharing on the demo server, on one map already merged
(registering and merging each user's own map and scene graph are steps 2-3, task 1 branch).

## What changed

| | |
|---|---|
| users | every request and live pose names its user (`user`; page `?user=` or the 사용자 field, `bridge.py --user`, `VLM_USER=` for walk_test.sh); guidance, missions, the live queue are per (scene, user) |
| shared state | `demo/shared.py`, one per scene: positions (area), blocks, checked search targets, reconnoitred areas, notes, the rally point, where each user's mission heads now; every change an event with a sequence number |
| one order | the server is the only writer, under one lock; `GET /api/shared?scene=&after=` gives every page the same events in the same order, plus the whole state (`reset` when a page fell behind the kept 2000) |
| evacuation / rally | start with every reported block; a new block from another user re-plans a running one only when its route passes it ('A님이 알린 막힌 곳을 피해 다시 안내합니다.') |
| search | targets another user confirmed are left out ('다른 사용자가 이미 확인한 n곳은 뺐습니다'); the one another user heads to now goes last and is skipped if still taken or checked when reached |
| recon | areas done by others left out; a note ('특이사항 ...') is shared at once; on arrival the others' notes are said |
| rally point | set by one user, said to everyone ('A님이 재집결 지점을 ...로 정했습니다.'); running rally guidance re-planned to it |
| others | '다들 어디 있어?', 'B 어디 있어?' (area, walking distance, mission, how old), 'B한테 가자' (guidance to B's area): code, no model |
| page | other users (purple, faint after 30 s), blocks (✕), checked targets (green ring), rally point (⚑), the others' events in the chat |
| map version | the export folder and dsg.json time; a page seeing another version reloads the map (for step 3) |

## Tests (tests/test_multiuser.py, lab_03, no model)

| case | result |
|---|---|
| A and B evacuate on the same route; A reports a block a third of the way | B re-planned with A's block, B's new route clear of it; C starting later takes it; 1 block event, 3 mission events |
| A and B search fire extinguishers and trash cans from the same spot | B's first target differs from A's; all targets confirmed, none twice, both found some |
| A and B reconnoitre the floor | B's order puts A's current area last; A's note shared before the area is done; C leaves A's area out |
| A sets the rally point | B told; B's '재집결하자' goes to the same point |
| positions | 'B 어디 있어?' area and walking distance; 'B한테 가자' guidance to B's area; other questions still go to the model |
| order | two reads give the same events, sequence strictly increasing, `after` returns only the later ones |

All tests: 65 passed.

## End to end: two recorded walks as two users (live/multi_replay.py, real model)

Walks 2026-11-22 (A) and 2026-11-24 from 62 s (B) posted to /api/live at once, questions at set times:

| t (s) | user | said | answer |
|---|---|---|---|
| 10 | A | 여기서 가장 가까운 출구로 대피하자 | 유리문(O390)으로 대피합니다 (24.9 m) |
| 17 | B | 대피하자 | 유리문(O390)으로 대피합니다 (21.7 m) |
| 22 | A | 앞이 막혔어요 | no way left for A (A was walking away from the exit in the recording; the block cut A's office off) |
| 30 | B | A 어디 있어? | A님은 사무실에 있습니다(여기서 걸어서 약 11 m). (code, 0.0 s) |
| 36 | A | 재집결 지점 추천해 줘 | 엘리베이터 앞 recommended and set; B heard 'A님이 재집결 지점을 엘리베이터 앞으로 정했습니다.' |
| 44 / 50 | B / A | 소화기 수색해 줘 | 3 targets each; B first O381, A first O429 (B's target went last for A) |

Both users read the same 18 shared events in the same order. B heard no re-plan after A's block (B's route is
re-planned only when it passes the block; the case where it does is the first unit test).

## Not yet

- One server on one laptop; several users need their devices on one local network (no internet) to reach it.
- A target or area skipped because another user was heading there is not taken back if that user stops before it.
- Each user's own map and scene graph are not merged yet (steps 2-3); everyone uses the one map loaded.
