# 여러 사용자 2단계 구현 (2026-12-14)

설계: `docs/design_multiuser_server.md` 3판. 2단계 항목(8장 표)을 한 노트북·한 프로세스 안에서 구현했다. 실물 기기 2대와 현장망은 아직 쓰지 않았다.

## 만든 것

| 설계 항목 | 구현 | 파일 |
|---|---|---|
| 4.3 SQLite 하나 | events, requests, users, devices, assignments, task_progress, observations, facts, rally 표. 한 기록자(잠금 + `BEGIN IMMEDIATE`), WAL, `synchronous=FULL` | `demo/store.py` |
| 6.10 재전송 규칙 | `Store.once(req_id, body)`: 쓰기와 응답을 한 트랜잭션에 저장. 같은 번호 + 같은 본문이면 이전 응답을 돌려주고, 본문이 다르면 `conflict`(409)로 거절하며 아무것도 바꾸지 않음 | `demo/store.py` |
| 3 사용자 관리 | 참가(이름·역할·팀 암호, `join_key`로 재전송 안전), 참가증, 연결 코드, 기기 세대(묶을 때마다 +1, 옛 세대 위치 버림), 위치 순번, 생존 신호(2분 없으면 연락 끊김), 위치 신선도 3 s | `demo/team.py` |
| 3 배정 | `assignment_id, revision, owner, mission_id, target_id, map_version, expires_at, status`. 자기 배정은 스스로, 남에게 주는 것은 지휘자. 한 대상은 한 사람(다른 사람이면 `taken`). 기한 지나면 회수(개정 +1), 지휘자가 다른 사람에게 재배정(개정 +1), 소유자 연장은 개정이 맞을 때만 | `demo/team.py` |
| 6.4 진행·관측·사실 분리 | 보고는 언제나 관측으로 한 번(`event_id`) 남고, 진행은 그 배정이 아직 보고자의 것이고 개정이 맞을 때만 반영. 사실은 관측자별 최신으로: 모두 찾음 = present, 모두 못 찾음 = not_detected(부재 확정 아님), 엇갈림 = needs_check. 정찰 구역은 메모만으로 완료가 아님(`visit` 따로 기록) | `demo/team.py`, `spatial/mission.py` |
| 2.1 명령 제안 → 확정, `rally_plan` 부수효과 제거 | 재집결 추천은 아무것도 바꾸지 않음. 지정은 `proposal`을 돌려주고 서버가 역할·지도 판·개정을 확인한 뒤 `apply_rally`. 정해 둔 곳이 없을 때의 '재집결하자'는 추천 지점으로 안내만 하고 공유 지점은 그대로 | `spatial/mission.py`, `demo/server.py` |
| 6.5 막힘 | 막힘 상태 하나(`SpatialIndex.blocks`)를 모든 경로 계산(안내, 수색, 정찰, 대피, 재집결, 사람에게 가기)이 씀. 기록: `block_id, map_version, places, segment, reporter, t_obs, status, revision`. 기준점은 보고자의 경로 위(또는 경로에서 간선 하나 거리). 경로가 없으면 1.5 m 안의 장소만, 아니면 거절. 해제는 번호로, 지휘자 명령으로만. 자동 삭제 없음 | `spatial/tools.py`, `spatial/follow.py`, `spatial/mission.py` |
| 6.10 안내 개정·큐 무효화 | 경로마다 `route_revision`. 새 안내나 새 경로는 새 `stream`이 되고, 페이지는 옛 스트림 문장을 대기열에서 버림 | `spatial/follow.py`, `demo/server.py`, `demo/index.html` |
| 6.10 말 시작 시점 고정 | 페이지가 말하기 시작 때의 수색 대상·배정(`at`)을 붙잡아 보냄. 임무가 이미 다음 대상으로 넘어갔으면 '찾음/없음'은 그 대상의 관측으로만 남고 지금 대상은 그대로 | `demo/server.py`, `demo/index.html` |
| 7 API | `POST /api/join, /api/link, /api/leave, /api/heartbeat, /api/pose, /api/report, /api/assign, /api/assignments/renew, /api/assignments/reassign, /api/command`, `GET /api/users, /api/assignments, /api/facts`. 응답에 `api_version`. 팀 암호가 있으면 `/api/ask`, `/api/live`에도 참가증 필요(401) | `demo/server.py`, `live/bridge.py`(`VLM_TOKEN`) |
| 서버를 현장망에 | `--host`(이 컴퓨터가 아니면 `--team-code` 필수), `--team-code`, `--state <sqlite 파일>` | `demo/server.py` |
| 2.4 실행기·공유 분리 | 사용자마다 `Executor` 하나(안내·임무, 안내 큐와 스트림, 위치 갱신과 보류, 임무 말, 말 시작 시점 대상, 공유 쪽으로 보내기). 공유 쪽과는 좁은 연결(`link`: shared, lock, ev, report, assign, others)로만 통함. `Demo`는 모델 질의, 팀 질문, 명령 확정, HTTP를 맡음 | `demo/executor.py`, `demo/server.py` |

팀 암호가 없으면 열린 팀으로 동작한다(지금의 노트북 데모). 이때는 페이지의 사용자 이름이 참가증 역할을 하고, 처음 보는 사용자는 지휘자로 친다. 그래서 기존 데모와 테스트가 바뀌지 않는다.

## 8장 2단계 통과 기준

| 기준 | 확인한 테스트 | 결과 |
|---|---|---|
| 기기 2대 동시 명령 | `test_team.py::test_two_devices_at_once`: 두 스레드가 30개씩 배정. 60개 모두 성공, 사건 순번은 겹침 없이 증가 | 통과 |
| 끊김 → 회수 → 복귀 때 옛 '찾음' 두 번 = 관측 1건, 배정 유지 | `test_team.py::test_taken_back_then_old_found_twice` | 통과: 첫 보고는 `observation_only`(배정 변경), 둘째는 `duplicate`, 새 소유자 C의 배정은 그대로, B의 연장 요청은 거절 |
| 응답 직전 강제 종료 뒤 재전송 1건 | `test_team.py::test_resend_after_a_stop_before_the_reply`: 커밋 뒤 DB를 닫고 같은 파일로 새로 열어 재전송. HTTP에서는 `test_team_http.py::test_report_resent_and_conflict` | 통과: 같은 응답(`resent`), 관측·진행 1건. 같은 번호에 다른 본문은 409 |
| 대원의 "모일 곳 추천"이 공유 지점을 안 바꿈 | `test_mission.py::test_rally_suggest_set_and_go`(추천·안내는 상태 불변), `test_team.py::test_rally_is_the_leaders`, `test_team_http.py::test_tokens_and_the_leaders_rally_point`(대원의 '재집결 지점은 X로 하자'는 거절, 지휘자는 확정되고 다른 사람에게 알림) | 통과 |
| 막힘 뒤 모든 안내가 우회·보류, 열린 평행 통로 사용 | `test_blocks.py` 8개(우회 경로에 막힌 장소 없음, 길이 없으면 보류, 수색·정찰 계획 우회, 벽 건너 장소를 기준점으로 고르지 않음, 해제 뒤 원래 길), `test_team_http.py::test_a_block_reroutes_plain_guidance_and_only_the_leader_clears_it`(일반 안내 중인 B가 원형 복도 대신 다른 통로로 우회하고 옛 문장 스트림이 바뀜. 대원의 해제는 거절, 지휘자 해제 뒤 원래 길) | 통과 |

전체 테스트: 91개 통과(2단계 worktree). 고정 규칙(본 트리)과 합친 뒤 116개 통과. `test_executor.py`는 HTTP와 `Demo` 없이 가짜 연결만으로 실행기가 수색 임무와 일반 안내를 끝까지 하는지 본다. 3단계에서 실행기를 기기로 옮길 때 이 경계를 그대로 쓴다.

모델 없이 도는 실행기 벤치(수정 전 → 후):

| 벤치 | 전 | 후 |
|---|---|---|
| bench_follow | 도착 80/80, 잘못된 재경로 1 | 같음(출력 JSON이 바이트 단위로 같음) |
| bench_rally | 목표 60/60, 우회 27/28 | 목표 60/60, 우회 28/28 |
| bench_rally `--n 10`(재집결 부수효과 제거만) | 목표 20/20, 우회 8/8 | 같음 |
| bench_evac | 도착·길없음 80/80, 길없음 7(맞음 7), 우회 53/53 | 도착·길없음 80/80, 길없음 9(맞음 9), 우회 53/53 |

bench_evac은 32번째 시도부터 막힘 기준점이 달라진다. 그 뒤로는 모의 보행의 난수 흐름이 바뀌므로, 차이의 일부는 잡음이다.

## 설계 선택

- **막힘 기준점**: 처음에는 "경로 위 장소만"으로 했다. 그런데 lab_03의 넓은 복도에서는 사용자가 걷는 직선이 장소 경로에서 약 1 m 떨어져 있어, 기준점이 엉뚱한 줄에 잡혔다. 그 결과 새 경로가 보고한 곳을 그대로 지났다. 그래서 경로 위 장소와 그 이웃(간선 하나)까지 허용한다. 간선은 걸을 수 있는 바닥이므로 벽 너머가 되지 않는다. 벽을 사이에 둔 장소 쌍(직선 1.53 m, 걸어서 8.2 m)은 시험에서 고르지 않았다.
- **사실 규칙**: 수색에서 '없음'은 부재를 확정하지 않는다(`not_detected`). 다른 사람이 '찾음'이라고 하면 `needs_check`로 바뀌어 누군가 다시 봐야 한다는 뜻이 된다.
- **회수**: 기한은 서버 시계로 판단한다. 끊긴 기기 쪽의 보수적 기한 판단(3장 '끊김 중 기한')은 기기가 생기는 3단계 일이다. 응답에 `server_now`와 `expires_at`을 넣어 둔 것은 그때 쓰기 위해서다.
- **사건 순서**: 팀 사건(참가, 배정, 관측, 재집결 확정)과 지도별 공유 사건이 한 표에 한 순번으로 쌓인다. 지도 구분이 없는 팀 사건(참가 등)은 모든 지도의 흐름에 나온다.

## 아직 안 한 것

- **2단계 선행 시험**(같은 시각 bag 두 개 재구축): 재구축 도구가 hydra-observation-ws에 있어 이 저장소 밖의 일이다.
- **실제 기기 2대·현장망에서 돌려 보기**: 지금은 같은 노트북 안의 스레드와 HTTP 요청으로만 확인했다.
- **페이지 화면**: 참가·지휘자·배정 화면은 없고 API만 있다. 지금 페이지는 `?token=`을 받아 질문에 붙이는 것까지만 한다.
- **실행기 분리의 남은 일(3단계)**: `link`를 기기→서버 HTTP 호출로 바꾸기, `link.shared`를 기기의 공유 사건 복제본으로 바꾸기, 다른 사용자 알림(막힘·재집결·해제)을 서버→기기 전송으로 바꾸기. 지도(`idx`, 막힘, 재집결 지점 포함)는 지금 한 프로세스 안에서 공유하므로, 기기마다 자기 사본이 필요하다.
- **3단계 이후**: 실행기를 Orin으로 옮기기, 기기 DB, 끊긴 상태의 보수적 기한, 판 꾸러미·전환, 업로드 판정, 영구 번호 등. Orin과 글래스가 있어야 시험할 수 있다.
- **막힘을 새 지도 판에서 `segment`로 다시 찾기**: 4·6단계 일이다.
