# Codex 대응책 제안 원문 (2026-12-02)

설계 2판(docs/design_multiuser_server.md)과 검토 기록(docs/design_multiuser_review.md)을 읽고 Codex가 낸 대응책 원문입니다(읽기 전용 검토, 파일 수정 없음). 우리 쪽 검토는 docs/design_multiuser_review.md 4절.

---

## 다중 사용자 서버 설계 v2 검토

**먼저 정할 것은 Orin이 끊겨도 지킬 동작, 보고를 한 번만 반영하는 규칙, 위치 지도와 씬그래프를 함께 여는 규칙입니다.** 이 세 가지는 새 지도를 병합하기 전에도 기존 지도 두 판과 기기 두 대로 검증할 수 있습니다. 반면 4.1의 **“메쉬 또는 위치 찾기 DB가 있으면 정합 가능”은 현재 도구 기준으로 틀립니다.** 정합기는 메쉬와 씬그래프, 자세 파일을 직접 읽습니다.

아래 판정은 **v2 문구를 구현 기준으로 사용할 수 있는지**에 대한 판단입니다. 시험은 모두 제안이며, 파일 변경이나 시험 실행은 하지 않았습니다. `신규`는 추가할 코드나 파일입니다. 단계 번호는 v2 §8을 따릅니다. [설계 v2](/home/etri/VLMBaseline/docs/design_multiuser_server.md:1) · [기존 지적 1–13](/home/etri/VLMBaseline/docs/design_multiuser_review.md:23)

## 기존 지적 1–13

### 1. 동시 녹화의 재생 시간과 세션 경계 — 불충분

- **이유와 권고** — 관측 시간과 재생 시간을 나눈 방향은 맞습니다. 자세 파일만 밀면 bag의 재생 시계와 이미지 헤더가 어긋납니다. 입력은 그대로 두고 재생용 사본을 만드는 방식을 권합니다. 별도 재생기를 만드는 방법도 있지만, 사본 방식은 기존 `ros2 bag play`를 재사용하고 같은 입력을 다시 시험하기 쉽습니다. `replay_manifest.json`에 `session_id`, `offset_ns`, `first_play_ns`, `last_play_ns`를 두고, 프레임·노드에는 `source_stamp_ns`, `play_stamp_ns`, `frame_id`를 둡니다. bag 기록 시각, 동적 메시지 헤더, 동적 TF, 자세·노드에 같은 오프셋을 적용합니다. 정적 TF는 세션별 원본을 검증하고 0 시각의 의미를 보존합니다.
- **코드** — `merge_sessions.sh`의 자세 합치기·bag 재생에 공통 전처리를 연결합니다. `pose_tf_player.py:PoseTfPlayer.__init__/on_clock/send_node`는 재생 시각과 세션을 읽고, 세션 첫 노드를 이전 세션과 잇지 않습니다. `export_keyframes.py`의 최상위 프레임 매칭은 세션 안에서만 최근접을 찾고 경계에서 다른 세션으로 넘어가지 않습니다. `build_map.sh`는 기존 `trigger_new_map`을 재사용하되 실제 새 지도 생성과 세션 간 ODOM 간선 0을 확인합니다. [병합 스크립트](/home/etri/hydra_ws/src/hydra-realtime/realtime/merge_sessions.sh:29) · [자세 재생](/home/etri/hydra_ws/src/hydra-realtime/realtime/pose_tf_player.py:65) · [키프레임 내보내기](/home/etri/hydra_ws/src/hydra-realtime/realtime/export_keyframes.py:87) · [위치 지도 빌드](/home/etri/VLMBaseline/scripts/build_map.sh:54)
- **시험·단계·난이도** — **5단계, 높음.** 시각이 완전히 같은 A·B bag에 서로 다른 이미지와 자세를 넣습니다. 두 프레임이 모두 남고, 재생 시계가 역행하지 않으며, 각 자세가 자기 이미지에 붙고, 세션 간 ODOM 간선은 0개여야 합니다. 하나라도 어긋나면 실패입니다. ROS bag 재작성 도구, Hydra에서 세션 첫 노드가 보존되는지 확인할 작은 입력, 10번 보정 검사가 필요합니다.

### 2. 업로드 성공과 병합 가능을 구분 — 틀림

- **이유와 권고** — §4.1의 DB 단독 정합 허용은 현재 코드와 맞지 않습니다. `align_sessions.py:main`은 양쪽 메쉬와 정합할 쪽의 씬그래프·관측 자세를 읽습니다. 등급은 화면 요약으로 유지하고, 서버는 `manifest.json`에 `schema_version`, `sensor_profile`, 파일 종류·크기·해시를, 검증 결과에는 `can_observe`, `can_align_mesh`, `can_rebuild_hydra`, `can_build_loc_db`, 실패 사유를 저장하는 방식을 권합니다. 지금은 메쉬 정합만 지원하고, DB 정합은 별도 경로가 검증된 뒤 추가합니다.
- **코드** — 신규 `sessions.py:validate_bundle`에서 파일 목록뿐 아니라 포맷, 필수 ROS 토픽, 몇 개의 실제 동기 프레임, 자세·보정의 짝을 확인합니다. `align_sessions.py:main`, `merge_sessions.sh`, `build_map.sh`의 입력 조건을 이 검사와 맞추고 각 도구는 그대로 재사용합니다. 저장 완료와 작업 가능 여부는 API에서 따로 돌려줍니다. [정합 입력과 출력](/home/etri/hydra_ws/src/hydra-realtime/realtime/align_sessions.py:129) · [위치 지도 입력](/home/etri/VLMBaseline/scripts/build_map.sh:24)
- **시험·단계·난이도** — **5단계, 중간.** DB만 있는 꾸러미, 해시는 맞지만 깊이 토픽이 빈 bag, 정상 RGB-D 꾸러미를 올립니다. 앞의 둘은 저장 여부와 별개로 해당 작업이 막히고, 정상 입력만 대상 작업에 들어가야 합니다. 빈 깊이 입력으로 빌드를 시작하면 실패입니다. 실제 글래스 센서 사양과 작업별 입력 표가 필요합니다.

### 3. 정합 점수와 실제 통행 가능성 — 불충분

- **이유와 권고** — v2는 필요한 검사를 짚었지만, 벽 양쪽이 모두 1.5m 안에 있으면 거리 기준만으로는 틀린 통로를 고를 수 있습니다. `alignment_report.json`에 후보 변환, 실제 겹친 구역의 양방향 거리·겹침률, 서로 떨어진 기준점, 새 간선별 통행 근거, 연결 성분과 출구 도달 결과를 남깁니다. 점수가 비슷한 후보를 가를 독립 근거가 없으면 섬으로 둡니다. 새 연결은 관측된 자유 공간과 연속 보행 기록으로 확인합니다. 출구 도달 검사는 안내를 허용하는 영역 전체에 적용하고, 섬에는 별도 상태를 부여합니다.
- **코드** — `align_sessions.py:coarse`가 서로 다른 상위 후보를 내도록 하고 `icp4`는 각 후보를 다듬는 데 재사용합니다. `SpatialIndex._pose_place`는 장소 경계, 벽, 거리, 후보 간 모호함을 보고 선택하거나 보류를 반환합니다. `Follower.start/update`, `SpatialIndex.where_am_i/guide_me`, 임무 계획기, `Demo._seen`에서 보류를 처리합니다. 위치에서 첫 장소, 마지막 장소에서 목적지까지의 짧은 연결도 같은 기준을 적용합니다. [정합 점수](/home/etri/hydra_ws/src/hydra-realtime/realtime/align_sessions.py:59) · [현재 위치 붙이기](/home/etri/VLMBaseline/vlmbaseline/spatial/tools.py:136) · [안내 시작](/home/etri/VLMBaseline/vlmbaseline/spatial/follow.py:91)
- **시험·단계·난이도** — **5단계 정합, 6단계 발행, 높음.** 닮은 평행 복도, 지도 밖 위치, 진짜로 이어지는 새 통로를 넣습니다. 앞의 둘은 잘못된 안내가 보류되고, 새 통로는 채택되며, 안내 영역에서 출구까지 갈 수 있어야 합니다. 벽을 건너는 경로나 정상 통로의 무조건 거부도 실패입니다. 벽·자유 공간 자료와 사람이 확인한 기준 경로가 필요합니다.

### 4. 위치 찾기 DB와 씬그래프를 한 판으로 전환 — 불충분

- **이유와 권고** — 묶음과 판 번호는 맞습니다. 다만 파일 해시만 맞아도 잘못 짝지은 파일을 발행할 수 있고, `PoseCore`만 초기화해도 옛 ROS 콜백이 들어올 수 있습니다. `manifest.json`에 `map_version`, `frame_id`, `db_sha256`, `export_sha256`, `align_schema`를 두고 `align.json`에도 입력 DB·export 해시를 기록합니다. 복제본 전체를 임시 경로에 받고 짝과 DB 노드 일치를 확인한 뒤, 전환 중 안내를 멈추고 위치 파이프라인과 실행기가 같은 판을 열도록 합니다. 새 판 위치 확인 뒤에 안내를 재개합니다.
- **코드** — `live/align.py:main`은 입력 출처와 매칭 품질을 기록합니다. `Bridge.__init__/tick`, `PoseCore.__init__/on_info/pose`는 판별 새 상태를 쓰고 옛 입력을 차단합니다. `server.py:export_version`의 수정 시각은 manifest 판 번호로 바꿉니다. `Demo.live_post/pose_hold`는 판·기기 세대·순번·센서 관측 시각을 검사하며, 같은 센서 표본을 다시 보내도 위치 수명이 늘지 않게 합니다. 기존 위치 튐·상실 판정은 재사용합니다. [보정표 생성](/home/etri/VLMBaseline/vlmbaseline/live/align.py:30) · [위치 계산](/home/etri/VLMBaseline/vlmbaseline/live/posecore.py:116) · [위치 수신](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:497) · [현재 판 번호](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:684)
- **시험·단계·난이도** — **3단계 단일 판, 4단계 전환, 높음.** 서로 다른 두 판의 DB·보정표를 섞고, 전환 직후 옛 콜백과 같은 자세의 반복 전송을 넣습니다. 섞인 판은 열리지 않고, 옛 콜백은 무시되며, 새 판에서 새 위치를 확인한 뒤에만 안내해야 합니다. 정상 지도에서도 재위치가 안 되면 실패입니다. 두 판의 DB·보정표·그래프와 정답이 있는 재생 기록이 필요합니다.

### 5. 모든 경로의 막힘 처리와 재집결 — 불충분

- **이유와 권고** — 같은 장소 집합을 닫으면 가까운 평행 통로도 함께 막힐 수 있습니다. 통로 간선을 기본 단위로 삼고, 넓은 위험 구역에만 장소 차단을 추가하는 방식을 권합니다. `block_id`, `map_version`, `edge_ids`, `segment`, `reporter`, `t_obs`, `status`, `revision`을 저장합니다. 오래된 막힘은 재확인 상태로 유지합니다. 새 판에서 어느 통로인지 애매하면 해당 구간 안내를 보류합니다. 재집결은 `area_id`, `anchor_xyz`, `map_version`, `revision`으로 비교합니다.
- **코드** — `SpatialIndex._dijkstra`에서 모든 호출자가 같은 차단 규칙을 쓰게 하고, `mission.py:Closed._dijkstra`의 필터 개념을 이곳에 합칩니다. `Follower.start/update`는 차단 개정이 바뀌면 남은 길과 거리 캐시를 다시 계산합니다. `Demo._sync/_rally_changed/_team`에도 같은 경로 상태를 적용하고 문장·화면선·남은 거리는 한 경로 결과에서 만듭니다. `EvacMission.add_block`의 우회 흐름은 재사용합니다. [현재 대피 차단](/home/etri/VLMBaseline/vlmbaseline/spatial/mission.py:360) · [막힘 공유](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:371) · [재집결 변경](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:407)
- **시험·단계·난이도** — **2단계 한 판, 3단계 오프라인, 4단계 이관, 높음.** 진행 중인 통로 하나를 막고 같은 이름의 다른 재집결 지점으로 바꿉니다. 일반 안내·수색·정찰·대피·재집결·팀원 안내가 모두 우회하거나 보류하고, 열린 평행 통로는 사용할 수 있어야 합니다. 예전 방향 문장이 나오거나 같은 이름의 새 지점을 무시하면 실패입니다. 통로를 식별할 그래프와 12번의 안내 무효화가 필요합니다.

### 6. 배정 회수와 늦은 임무 보고 — 불충분

- **이유와 권고** — 임무·대상·시각에 더해 **어느 배정에서 나온 보고인지**가 필요합니다. `assignment_id`, `assignment_revision`, `owner`, `mission_id`, `leg_id`, `target_id`, `map_version`, `expires_at`, `status`를 저장합니다. 기기는 발화 녹음 시작 시점의 배정·대상과 `req_id`를 일지에 고정합니다. 서버가 소유자·배정 개정·기한·다리를 한 트랜잭션에서 검사한 뒤 완료를 반영합니다. 늦거나 회수된 배정의 유효한 보고는 원래 대상 관측으로 보존합니다.
- **코드** — `SearchMission.control/_record`와 `ReconMission.control/_record`에 확인된 대상 문맥을 넘깁니다. 현재 대상인 `self.order[self.i]`를 읽어 늦은 말을 처리하는 경로는 막습니다. `Demo.ask/_sync`의 명령 처리 부분을 분리하고, `index.html:micStart/micStop`과 Orin 음성 입력에서 같은 문맥을 전달합니다. 기존 “찾음/없음/다음” 규칙은 재사용합니다. [수색 결과 처리](/home/etri/VLMBaseline/vlmbaseline/spatial/mission.py:245) · [정찰 결과 처리](/home/etri/VLMBaseline/vlmbaseline/spatial/mission.py:793) · [녹음 시작](/home/etri/VLMBaseline/vlmbaseline/demo/index.html:493)
- **시험·단계·난이도** — **2단계 서버, 3단계 오프라인, 높음.** A가 끊긴 사이 X의 배정을 B에게 넘긴 뒤 A의 이전 ‘찾음’을 두 번 보냅니다. X의 관측 한 건만 남고 B의 배정과 A의 현재 대상은 유지되어야 합니다. 회수와 갱신이 동시에 들어와도 소유자는 한 명이어야 합니다. 7번의 저장과 8번의 결과 구분이 선행 조건입니다.

### 7. 사건 보존, 발행과 되돌리기의 기준 순번 — 불충분

- **이유와 권고** — `events.jsonl`과 `requests.jsonl`을 따로 쓰면 둘 사이에서 서버가 꺼졌을 때 같은 요청이 다시 반영될 수 있습니다. 파일 두 개보다 단일 `state.sqlite`를 권합니다. `events(seq, event_id, source_map, kind, payload)`, 요청 키·본문 해시·응답, 현재 발행 번호, 판별 반영 상태를 트랜잭션으로 묶습니다. `publication`에는 `activation_id`, `base_activation_id`, `candidate`, `cutoff_seq`, `applied_seq`를 둡니다.
- **코드** — `Shared.add/since`의 조회 형태를 재사용하고 저장은 DB로 바꿉니다. 후보는 고정 순번까지 준비한 뒤 새 사건을 이어 반영합니다. 공개 직전 단일 기록자가 마지막 순번까지 반영하고 현재 판 포인터를 같은 트랜잭션에서 바꿉니다. 되돌리기도 새 `activation_id`를 발급하는 발행으로 처리합니다. 원본 사건은 보존하고 판별 변환 결과는 `event_id`로 한 번만 적용합니다. [현재 메모리 사건 기록](/home/etri/VLMBaseline/vlmbaseline/demo/shared.py:27) · [발행·되돌리기 설계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:251)
- **시험·단계·난이도** — **2단계 재시작·중복, 4단계 전환·되돌리기, 6단계 병합 발행. 높음.** 응답 직전 강제 종료, 발행 중 막힘 추가, 뒤이어 되돌리기를 넣습니다. 재시작·재전송 후 사건은 한 건이고, 양쪽 판에서 적용 가능한 막힘이 보존되어야 합니다. 순번 누락, 이중 적용, 화면과 서버의 서로 다른 활성 판은 실패입니다. 트랜잭션 저장소와 판 간 참조 변환이 필요합니다.

### 8. 임무 완료·관측·지도 사실 분리 — 충분

- **이유와 권고** — §6.4는 원래의 혼동을 해소합니다. ‘없음’은 해당 배정의 작업 결과가 될 수 있고, 실제 부재로 확정하려면 별도 증거가 필요합니다. `task_progress`에는 배정·범위·처리 결과, `observations`에는 관측자·판·시각·시야·가림·근거, `facts`에는 서버 판정·근거 ID·이력을 둡니다. 정찰 범위는 당시의 장소 목록이나 영역으로 고정합니다. 메모만 남기면 관측으로 저장하고, 같은 임무의 완료는 명시 확인으로 기록합니다. 새 관측이 기존 증거와 엇갈리면 확인 대기로 둡니다.
- **코드** — `Demo._sync/_notes`에서 기록 종류를 구분합니다. `Shared.skip_obj/skip_area`는 현재 임무 범위의 완료·배정을 조회합니다. `SearchMission._record`와 `ReconMission._record`의 기존 결과 흐름은 유지하되 명시 확인, 건너뜀, 미확인, 메모를 따로 보냅니다. [현재 결과 공유](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:347) · [현재 건너뛰기](/home/etri/VLMBaseline/vlmbaseline/demo/shared.py:59)
- **시험·단계·난이도** — **2단계 분리, 6단계 범위 이관, 중간.** 가려진 물체의 ‘없음’, 메모 후 이탈, 완료한 정찰 구역의 확장을 넣습니다. 각각 부재 미확정, 정찰 미완료, 추가 범위 미정찰이어야 합니다. 이 결과 때문에 후속 임무가 대상을 건너뛰면 실패입니다. 배정 ID와 관측 증거 형식이 필요합니다.

### 9. 영구 번호의 분리와 사람 검토 이관 — 충분

- **이유와 권고** — 이력 보존과 모호한 참조 처리가 원래 지적을 직접 해결합니다. `id_map.json`에 판별 `persistent_id ↔ node_id`와 상태를, 서버에는 `identity_changes(op, inputs, outputs, evidence_ids, candidate_version)`와 `review_decisions(subject_id, scope, value, evidence_ids, reviewer)`를 둡니다. 분리 뒤 어느 물체인지 증거로 확인되는 결정만 해당 물체로 넘깁니다. 예전 번호와 증거가 모호한 결정은 검토 대기로 남깁니다.
- **코드** — 신규 병합기의 `resolve_identity`가 정합된 관측을 받아 번호를 결정합니다. `align_sessions.py:transform_observations`는 자세 변환에 재사용하고 세션·원래 프레임 출처를 보존합니다. `loader.py:load_export/attach_vlm`에서 영구 번호와 표시용 `O…`를 구분하며, `SpatialIndex.object_info`는 모호한 예전 번호에 후보를 돌려줍니다. 사건이나 보강 설명을 두 후보에 자동 복제하면 잘못된 결정도 복제되므로 검토 대기를 권합니다. [관측 자세 변환](/home/etri/hydra_ws/src/hydra-realtime/realtime/align_sessions.py:105) · [현재 노드와 보강 로딩](/home/etri/VLMBaseline/vlmbaseline/scene/loader.py:93)
- **시험·단계·난이도** — **6단계, 높음.** 의자 두 개를 하나로 묶었다가 나누고, 한 의자에만 해당하는 삭제 결정과 대상이 모호한 옛 보고를 넣습니다. 삭제는 증거가 맞는 의자에만 적용되고 옛 보고는 후보 둘을 유지해야 합니다. ID 재사용, 두 의자 동시 삭제, 잘못된 자동 귀속은 실패입니다. 3번의 정합 근거와 8번의 증거 연결이 필요합니다.

### 10. 여러 카메라의 보정과 VLM 근거 — 충분

- **이유와 권고** — 프레임별 보정 보존과 혼합 입력 보류는 첫 운영 기준으로 충분합니다. `calibrations/<calibration_id>.json`에 해상도·내부 보정·왜곡·깊이 정렬과 단위·`body_T_sensor`를 두고, 프레임과 근거 이미지가 이를 참조하게 합니다. 장치 이름이 같아도 보정값이 다르면 별개로 봅니다. 단일 보정의 기존 export는 그 보정을 모든 프레임에 적용할 수 있을 때 읽습니다.
- **코드** — `merge_sessions.sh`와 `build_map.sh`는 지원하지 않는 보정 조합을 실행 전에 막습니다. `export_keyframes.py` 최상위 내보내기와 `viewer_index`, `loader.py:load_export`, `views.py:project/best_views`는 프레임의 보정과 이미지 크기를 씁니다. `live/align.py:main`의 첫 키프레임 보정과 `PoseCore.__init__`의 단일 외부 보정도 확인합니다. 실시간 자세에는 현재 Orin에 연결된 글래스의 보정을 명시적으로 사용합니다. [내보내기의 첫 보정 선택](/home/etri/hydra_ws/src/hydra-realtime/realtime/export_keyframes.py:87) · [투영과 근거 선택](/home/etri/VLMBaseline/vlmbaseline/scene/views.py:13) · [위치 보정표 생성](/home/etri/VLMBaseline/vlmbaseline/live/align.py:50)
- **시험·단계·난이도** — **5단계 입력 차단, 6단계 근거 검증, 중간.** 해상도와 초점 거리가 다른 두 카메라로 같은 표식을 찍습니다. 혼합 재구축은 지원 전 보류되고, 각 카메라의 근거 상자는 자기 이미지의 정답 픽셀에 맞아야 합니다. 첫 카메라 보정으로 두 번째 이미지가 잘리면 실패입니다. 보정 표본과 픽셀 정답이 필요합니다.

### 11. 모델 위치와 무관한 명령 실행 — 불충분

- **이유와 권고** — 현재 `Demo.ask`는 도구 호출 기록으로 임무를 시작하며, `rally_plan`은 추천과 일부 안내에서도 공유값을 바꿉니다. `CommandProposal(kind, args, map_version, expected_mission_revision)`과 `CommandResult(status, revision, reason)`을 분리합니다. 고정 명령을 먼저 처리하고, 모델은 읽기 도구나 명령 제안만 반환합니다. Orin의 실행기는 로컬 안내·대피·유효한 배정 진행을 맡고, 공유 재집결 지정은 서버가 지휘자 명령으로 확정합니다.
- **코드** — `Agent.ask`의 `SpatialIndex.call` 경로를 읽기용으로 제한하고, `Demo.ask/_start_follow`에서는 도구 기록만으로 시작하는 흐름을 제거합니다. 신규 `executor.py:apply_command`가 판·위치·역할·현재 상태를 다시 검사한 뒤 기존 `Follower`와 임무 클래스의 `start/control`을 호출합니다. `mission.py:rally_plan`은 추천과 조회가 상태를 건드리지 않도록 바꿉니다. [도구 호출](/home/etri/VLMBaseline/vlmbaseline/spatial/agent.py:234) · [도구 기록에서 임무 시작](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:244) · [재집결 값 변경](/home/etri/VLMBaseline/vlmbaseline/spatial/mission.py:1008)
- **시험·단계·난이도** — **2단계 역할·명령 분리, 3단계 Orin, 중간~높음.** ‘모일 곳 추천해 줘’, 대원의 지정 요청, 판 전환 뒤 도착한 서버 모델 제안, 모델을 끈 상태의 ‘대피’를 넣습니다. 앞의 세 입력은 공유 지점이나 기존 임무를 바꾸지 않고, 마지막 입력은 위치가 유효하면 로컬 대피를 시작해야 합니다. 4·6번의 판·임무 검증이 필요합니다.

### 12. 위치·연결·배정·안내의 서로 다른 수명 — 불충분

- **이유와 권고** — v2는 세 수명을 나눴지만 안내에는 같은 임무 안에서 우회한 경우를 구별할 정보가 없습니다. `pose_observed_at`, `last_heartbeat_at`, `assignment_expires_at`을 각각 보관하고, 안내에는 `stream_id`, `seq`, `mission_id`, `leg_id`, `route_revision`, `map_version`, `expires_at`을 둡니다. 팀원의 오래된 위치는 마지막 확인 시각과 함께 표시하고 안내 목적지로 쓰지 않습니다. 큐 공백·재시작·경로 변경 시 현재 상태를 읽고 이전 문장과 음성 대기열을 버립니다.
- **코드** — `Demo._say/live_get/pose_hold/_team/_where`, `Bridge.tick`, `index.html:livePoll/sayNext`를 수정합니다. 현재의 50개 큐는 짧은 전달 버퍼로 재사용합니다. Orin에서는 로컬 실행기의 현재 안내가 우선입니다. [현재 안내 큐와 위치 수신](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:490) · [팀원 위치로 안내](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:425) · [화면의 안내 수신](/home/etri/VLMBaseline/vlmbaseline/demo/index.html:458)
- **시험·단계·난이도** — **2단계 수명·조회, 3단계 로컬 안내, 중간.** 위치만 4초 멈추되 heartbeat는 유지하고, 다른 시험에서 51개 안내를 건너뛴 뒤 서버를 재시작합니다. 첫 경우 연결과 배정은 그대로이며 위치만 오래된 것으로 표시되어야 합니다. 두 번째는 현재 상태로 복구하고 예전 회전 문장을 읽지 않아야 합니다. 위치 반복 입력으로 신선도가 되살아나도 실패입니다. 4·6번 규칙과 음성 큐 중단 기능이 필요합니다.

### 13. 위험한 가정을 초기에 검증하는 단계 — 불충분

- **이유와 권고** — §8의 순서는 개선됐습니다. 하지만 Orin·글래스 실물에서 오프라인 음성이 가능한지와, 동시 녹화를 재구축할 수 있는지는 여전히 늦게 드러날 수 있습니다. 2단계 시작에 두 가지 작은 실물 시험을 두고 이후 해당 단계에서 전체 통합 시험을 권합니다. `tests/fixtures`에 입력 녹화와 기대 결과를 두고, 실행 보고에는 장치·센서·모델·지도 판, 지연·누락·잘못된 안내 건수를 기록합니다.
- **코드** — `live/multi_replay.py:main` 또는 같은 입력을 쓰는 신규 시험 실행기에 지연·재전송·망 단절·서버 강제 종료를 넣습니다. 기존 재생기와 질문 40·대화 42 벤치는 재사용합니다. 실물 시험은 센서와 음성, 지도 재생 시험은 시간·보정·그래프 경계를 우선 봅니다. [현재 재생기](/home/etri/VLMBaseline/vlmbaseline/live/multi_replay.py:39) · [v2 단계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:288)
- **시험·단계·난이도** — **2단계 선행 시험, 3–6단계 정식 통과 시험, 중간.** 끊긴 상태로 Orin을 켜서 위치를 확인하고 음성으로 대피를 시작합니다. 별도로 같은 시각의 짧은 bag 두 개를 재구축합니다. 기기 시험은 서버 없이 기본 안내가 나오고, bag 시험은 출처 혼동과 세션 경계 간선이 0이어야 합니다. 둘 중 하나라도 실패하면 해당 구현의 전제를 먼저 고칩니다. 실물 한 세트와 짧은 정답 녹화가 필요합니다.

## 의존 관계와 권장 구현 순서

1. **13번 선행 시험부터 시작합니다.** Orin·글래스 실물 시험과 동시 bag 시험은 병행할 수 있습니다. 센서 입력이 확정되면 2번과 10번의 지원 범위를 고정합니다.
2. **2단계에는 7번의 저장부터 만들고 8번과 6번을 붙입니다.** 요청의 중복 방지와 사건 저장이 먼저 있어야 늦은 보고와 배정 회수를 검증할 수 있습니다. 이어서 11번의 실행 권한을 분리하고, 5번의 한 판 경로 처리와 12번의 안내 무효화를 함께 검증합니다.
3. **3단계에는 고정된 한 판으로 Orin 독립 동작을 완성합니다.** 4번의 판 식별·위치 신선도에 5·6·11·12번을 연결합니다. 망 단절, 재부팅, 배정 만료를 실물에서 통과시킵니다.
4. **4단계에는 미리 만든 두 판으로 4·7번의 전환과 되돌리기를 시험합니다.** 5번의 막힘 이관은 단순한 판부터 확인합니다. ID 분리나 큰 좌표 변경이 필요한 사례는 6단계에서 추가합니다.
5. **5단계에는 2·10번 입력 검사 → 1번 동시 재생 → 3번 정합·통행 검증 순으로 진행합니다.** 6단계에서 9번 영구 번호, 8번 정찰 범위와 5번 막힘 이관, 10번 근거 투영을 붙인 뒤 7번 발행 절차에 연결합니다.

## v2에서 새로 생긴 위험

### 새 위험 1. §2.2 서버·기기 모델의 답이 뒤늦게 합쳐짐 — 불충분

- **권고·코드** — 서버 보강 작업에는 `job_id`, `base_map`, `object_id`, `evidence_ids`, `model_revision`, `prompt_revision`을 고정하고 발행 후보에만 결과를 반영합니다. 서버 대화 요청에는 `turn_id`, `map_version`, `deadline`을 붙입니다. 답이 돌아왔을 때 대화 차례나 판이 달라졌으면 버립니다. `Agent.ask`는 읽기 질의에 재사용하고 `Demo.ask`와 신규 기기 질의 흐름에서 시간 제한과 결과 채택을 처리합니다. [대화·보강 배치](/home/etri/VLMBaseline/docs/design_multiuser_server.md:59) · [현재 질의 실행](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:222)
- **시험·단계·난이도** — **3단계 대화, 6단계 보강, 중간.** 서버 답을 지연시키고 사용자가 새 질문을 하거나 판을 바꿉니다. 늦은 답은 현재 안내·임무를 바꾸지 않아야 합니다. 분리된 물체에 옛 보강 결과가 붙어도 실패입니다. 차례·판·영구 번호가 필요합니다.

### 새 위험 2. §2.3 작은 모델 점수와 실제 오프라인 음성 성능의 차이 — 불충분

- **권고·코드** — 질문 정확도와 음성 명령 정확도를 따로 봅니다. 2B·4B 텍스트 모델은 동일 입력과 설정으로 비교한 뒤 실물에서 통과하는 가장 작은 모델을 권합니다. 안전 명령은 로컬 고정 규칙과 로컬 음성 입력·출력으로 유지합니다. `device_profile.json`에 모델·런타임 판, 로컬 파일 경로, 실행 한도를 기록합니다. `Listener._load/text`, `Speaker._load/wav`, `Agent._gen`을 재사용하되 현장에서는 준비된 로컬 파일로 시작하고, 메모리나 발열이 한계에 닿으면 관찰·자유 대화부터 줄입니다. **가설**로, 모델 단독 벤치가 빨라도 위치 추적·음성을 함께 켜면 3초 목표를 넘길 수 있습니다. [현재 음성 인식](/home/etri/VLMBaseline/vlmbaseline/demo/stt.py:17) · [현재 음성 합성](/home/etri/VLMBaseline/vlmbaseline/demo/tts.py:47) · [모델 실행](/home/etri/VLMBaseline/vlmbaseline/spatial/agent.py:109)
- **시험·단계·난이도** — **2단계 실물 확인, 3단계 통과, 높음.** 망이 끊긴 상태에서 부팅하고, 이동·소음·오인하기 쉬운 발화와 연속 질의를 넣습니다. v2의 −5%p·명령 오작동 0·말 끝부터 응답 p90 3초 기준을 실물 전체 흐름에서 측정합니다. 평균 점수를 통과해도 대피 명령 오작동이나 위치 처리 중단이 있으면 실패입니다. 실제 메모리·전력 설정과 글래스 입출력 연결이 필요합니다.

### 새 위험 3. §2.2 현장 검출 실패가 물체 부재로 굳어짐 — 불충분

- **권고·코드** — 관찰 결과를 `seen`, `not_detected`, `not_observable`로 구분하고 `frame_id`, `calibration_id`, 촬영 당시 자세 품질, 시야·가림, 검출기 버전을 기록합니다. RGB만 있는 글래스에서 가림을 판단하기 어려운 경우 부재 확정을 보류합니다. `views.py:project/best_views`의 투영·가림 검사는 보정과 깊이가 검증된 프레임에 재사용하고, 신규 `observations.py:classify_evidence`에서 관측이 사실 판정에 쓰일 수 있는지 판단합니다. [현장 관찰 설계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:59) · [현재 가림 검사](/home/etri/VLMBaseline/vlmbaseline/scene/views.py:44)
- **시험·단계·난이도** — **3단계 수집, 6단계 사실 판정, 중간.** 가린 물체, 시야 밖 물체, 정상 시야에서 여러 번 본 빈 자리를 입력합니다. 앞의 둘은 부재 증거로 채택되지 않고 마지막만 검토 후보가 되어야 합니다. 사진과 다른 자세가 증거에 붙어도 실패입니다. 센서 사양과 8·10번이 필요합니다.

### 새 위험 4. §2.4 Orin 재부팅과 양쪽 실행기의 상태 충돌 — 불충분

- **권고·코드** — 사용자 임무의 실행 주체는 Orin 하나로 둡니다. 서버는 배정과 공유 사건을 확정합니다. 기기의 `device.sqlite`에 `mission_id`, `leg_id`, `target_id`, `map_version`, `assignment_revision`, 임무 상태와 전송 대기 사건을 함께 저장합니다. 재부팅 뒤 기존 방향 문장을 이어 읽기 전에 같은 판에서 위치를 다시 확인하고 현재 길을 계산합니다. `Demo._start_follow/follow_update/_sync`에서 실행과 공유를 분리하고 `Follower`와 임무 클래스는 재사용합니다. [현재 임무 업데이트](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:319) · [기기 실행 설계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:98)
- **시험·단계·난이도** — **3단계, 높음.** 오프라인에서 ‘찾음’ 저장 직후 전원을 끊습니다. 재부팅 뒤 위치 확인부터 하고, 복귀 시 결과 한 건만 전송하며 서버 실행기가 임무를 따로 진행하지 않아야 합니다. 목표 진행이 두 번 바뀌거나 오래된 길을 말하면 실패입니다. 6·7·11·12번이 필요합니다.

### 새 위험 5. §3 배정 시계와 기기 세대가 오프라인 기록을 잃게 함 — 불충분

- **권고·코드** — 배정 기한은 서버가 확정합니다. Orin은 마지막 동기화에서 받은 `server_now`, `expires_at`, 시각 오차 상한을 기기의 단조 증가 시계에 연결해 보수적으로 판단합니다. 재부팅이나 시계 불확실성으로 기한을 검증할 수 없으면 팀 배정 진행을 보류하고 안내·대피·관측은 계속합니다. 위치는 `(user_id, device_gen, pose_seq)`로 최신값을 고릅니다. 이전 세대의 상태 변경은 막되 이미 기록된 유효한 관측은 `event_id`, 원래 세대·판·배정 문맥으로 중복 없이 받습니다. `Demo.live_post`와 신규 배정·동기화 처리에 서로 다른 규칙을 둡니다. [기기 세대·배정 기한](/home/etri/VLMBaseline/docs/design_multiuser_server.md:104) · [현재 위치 수신](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:497)
- **시험·단계·난이도** — **2단계 회수·교체, 3단계 시계·재부팅, 높음.** 기기 시계를 뒤로 돌리고 새 Orin을 묶은 뒤 옛 위치와 미전송 관측을 보냅니다. 옛 위치는 무시되고 관측은 한 건 남으며, 만료한 배정은 되살아나지 않아야 합니다. 6·7번과 시각 오차 측정이 필요합니다.

### 새 위험 6. §4.1 이어 올리기와 등급 상향이 충돌 — 불충분

- **권고·코드** — `upload_id`, `manifest_revision`, `file_id`, `committed_offset`, `expected_size`, `expected_sha256`, `validation_state`를 저장합니다. 수신 서버는 확정한 오프셋만 이어 받고 재전송된 같은 바이트는 한 번만 반영합니다. `done`에서 크기·해시와 2번의 입력 검사를 통과한 뒤 사용 가능 상태를 공개합니다. bag을 나중에 추가하면 새 manifest 개정으로 올리고, 실행 중인 병합 작업은 입력 개정을 고정합니다. 신규 `sessions.py:put_chunk/finalize`와 기존 빌드 스크립트를 이 계약으로 연결합니다. [꾸러미 업로드 설계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:119) · [현재 병합 입력](/home/etri/hydra_ws/src/hydra-realtime/realtime/merge_sessions.sh:29)
- **시험·단계·난이도** — **5단계, 중간.** 조각 전송 직후 응답 유실, 오프셋 충돌, 업로드 도중 `done`, 정상 bag 추가를 시험합니다. 불완전한 개정은 빌드에 들어가지 않고, 최종 검증된 개정만 등급이 올라야 합니다. 재시작 뒤 확정 오프셋이 틀려도 실패입니다. 파일별 검사값과 2번의 능력 판정이 필요합니다.

### 새 위험 7. §4.2 부분 배포와 오프라인 기기의 판 차이 — 불충분

- **권고·코드** — 서버의 `activation_id`와 기기가 실제 사용하는 `active_map`을 따로 기록합니다. Orin은 `staged_map`, `active_map`, `last_good_map`을 갖고, 새 판에 위치를 맞추기 전까지 진행 상태를 알립니다. 새 판을 받지 못한 기기는 기존 판으로 오프라인 기능을 계속하고, 서버는 그 기기가 새 판의 팀 배정을 받을 수 없음을 표시합니다. 이전 판 보고에는 원래 판을 보존합니다. 신규 `bundles.py:stage/activate`, `Bridge.__init__`, `Demo.live_post/shared_get`에서 판별 상태를 관리합니다. [판 묶음](/home/etri/VLMBaseline/docs/design_multiuser_server.md:140) · [전환 중 동작](/home/etri/VLMBaseline/docs/design_multiuser_server.md:222)
- **시험·단계·난이도** — **4단계, 높음.** A는 다운로드 중 저장 공간이 부족하고 B는 새 판을 연 상태에서 재시작합니다. A의 마지막 정상 판은 열리고 B는 DB·그래프를 같은 판으로 재개해야 합니다. 두 기기의 위치를 같은 좌표로 그대로 합치거나 A의 오프라인 기능이 중단되면 실패입니다. 4·7번과 Orin 저장 공간 실측이 필요합니다.

### 새 위험 8. §6.15 재생용 시간이 현장 관측 시간으로 사용됨 — 불충분

- **권고·코드** — 1번의 두 시각에 더해 `clock_domain`, `clock_epoch`, `sensor_stamp_ns`, 서버 시각 추정치와 오차 범위를 보존합니다. 기기가 도중에 재부팅하거나 시계를 고친 경우 새 구간으로 표시합니다. `align_sessions.py:transform_observations`, `live/align.py:main`, `export_keyframes.py:viewer_index`에서 재생용 시각은 자세·DB·키프레임 연결에만 씁니다. 보강과 관측의 최신성은 원래 시각과 오차 범위를 쓰고 순서를 판단하기 어려우면 확인 대기로 둡니다. [동시 녹화 설계](/home/etri/VLMBaseline/docs/design_multiuser_server.md:258) · [현재 보정표의 시간 매칭](/home/etri/VLMBaseline/vlmbaseline/live/align.py:37)
- **시험·단계·난이도** — **5단계 출처 보존, 6단계 관측 판정, 중간.** B가 실제로 먼저 찍었지만 파일 재생에서는 나중에 처리되도록 하고 중간에 시계 점프를 넣습니다. 재생 순서가 최신 사실을 고르지 않아야 하며 시각이 겹쳐 불확실한 두 관측은 둘 다 남아야 합니다. 1번의 재생 목록과 시각 품질 기록이 필요합니다.

### 새 위험 9. §6.16 같은 글래스에서도 녹화 중 보정이 바뀜 — 불충분

- **권고·코드** — **가설**로, 스트림 재연결이나 해상도 전환이 한 녹화 안에서 보정 체계를 바꿀 수 있습니다. 장치별 ID만 두지 말고 `calibration_id`, `first_frame_id`, `last_frame_id`, 해상도·깊이 정렬 정보를 구간별로 기록합니다. 첫 지원 범위에서는 보정이 바뀐 녹화를 구간으로 나눠 호환 구간만 빌드합니다. Hydra 입력의 `ros_sensors.cpp:loadSensor`는 시작 때 `CameraInfo`로 카메라를 초기화하므로 토픽을 계속 보내는 것만으로 보정 변경이 적용된다고 가정하지 않습니다. `merge_sessions.sh`와 `export_keyframes.py`에 구간 검사를 연결합니다. [Hydra 카메라 초기화](/home/etri/hydra_ws/src/hydra_ros/hydra_ros/src/input/ros_sensors.cpp:213) · [병합의 첫 카메라 준비](/home/etri/hydra_ws/src/hydra-realtime/realtime/merge_sessions.sh:104)
- **시험·단계·난이도** — **5단계 차단, 6단계 근거 확인, 중간.** 같은 장치 녹화 중간에 해상도·보정값을 바꿉니다. 구간 경계를 검출하고 이후 프레임에 앞 보정을 적용하지 않아야 합니다. 자동으로 통합 빌드에 들어가면 실패입니다. 실제 스트림 메타데이터와 10번의 보정 목록이 필요합니다.

### 새 위험 10. §7 API 재시도·오류·재동기화의 의미가 제각각 — 불충분

- **권고·코드** — `api_version`과 요청별 성공·거부 형식을 고정합니다. 같은 `req_id`와 같은 본문은 기존 결과를 돌려주고 본문이 다르면 충돌을 반환합니다. `join`은 토큰 발급 전이므로 참가 재시도 키를 따로 정의하고, 위치는 세대·순번, 업로드는 파일·오프셋을 사용합니다. 갱신·되돌리기는 기대하는 배정 개정·활성 판 번호를 받습니다. 공유 조회는 `stream_id`, `snapshot_seq`, `next_seq`, `reset_reason`을 돌려줍니다. 복귀 시 미전송 관측을 중복 없이 받으면서, 상태를 바꾸는 명령은 최신 배정·판 확인 뒤 처리합니다. `make_handler`의 `H.do_GET/do_POST`와 `Shared.since`를 재사용해 검사를 한곳에서 적용합니다. [API 초안](/home/etri/VLMBaseline/docs/design_multiuser_server.md:268) · [현재 요청 처리](/home/etri/VLMBaseline/vlmbaseline/demo/server.py:568) · [현재 공유 조회](/home/etri/VLMBaseline/vlmbaseline/demo/shared.py:47)
- **시험·단계·난이도** — **2단계 핵심 API, 3단계 복귀, 4–5단계 판·업로드, 중간~높음.** 참가·갱신 응답 유실, 같은 키에 다른 본문, 오래된 되돌리기 요청, 누락된 공유 순번을 각각 재현합니다. 유실은 중복 생성 없이 복구되고 충돌은 상태를 바꾸지 않으며, 순번 누락은 현재 상태 조회로 복구해야 합니다. 재전송으로 배정 기한이나 재집결 지점이 두 번 바뀌면 실패입니다. 6·7·12번의 저장·버전 규칙이 필요합니다.

