"""Stage 5 (design 4.1, 4.3, 6.16): a session bundle judged per task from what is in it, and the upload carried on
where it stopped. Small synthetic sessions: a ROS 2 sqlite3 bag written here (camera_info encoded as CDR), keyframes,
calibration, a mesh header."""
import json
import sqlite3
import struct
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team
from vlmbaseline.sessions import bundle as B
from vlmbaseline.sessions import upload as U

T0 = 1_794_549_800_000_000_000
FX = 607.1
CALIB = {"sensors": {"camera": {"width": 848, "height": 480, "fx": FX, "fy": FX, "cx": 422.0, "cy": 254.0}}}


def cdr_camera_info(stamp, w=848, h=480, fx=FX):
    """sensor_msgs/CameraInfo as ROS 2 writes it (little endian CDR, alignment counted after the 4-byte header)."""
    b = bytearray(b"\x00\x01\x00\x00")

    def al(n):
        b.extend(b"\x00" * ((-(len(b) - 4)) % n))

    def u32(v):
        al(4)
        b.extend(struct.pack("<I", v))

    def text(s):
        u32(len(s) + 1)
        b.extend(s.encode() + b"\x00")

    def f64(vs):
        al(8)
        b.extend(struct.pack(f"<{len(vs)}d", *vs))

    u32(stamp // 10**9)
    u32(stamp % 10**9)
    text("camera_color_optical_frame")
    u32(h)
    u32(w)
    text("plumb_bob")
    u32(5)
    f64([0.0] * 5)
    f64([fx, 0, 422.0, 0, fx, 254.0, 0, 0, 1])
    f64([1, 0, 0, 0, 1, 0, 0, 0, 1])
    return bytes(b)


def write_bag(path, n=60, depth_bytes=814_152, drop=(), calib_at=None):
    """A bag of n RGB-D frames at 15 Hz with IMU and odometry; topics in drop are left out (declared, no messages);
    from frame calib_at on, the camera_info is another calibration."""
    path.mkdir(parents=True)
    db = sqlite3.connect(path / "bag_0.db3")
    db.executescript("""CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,
        serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL, type_description_hash TEXT NOT NULL);
        CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, timestamp INTEGER NOT NULL,
        data BLOB NOT NULL);""")
    topics = [B.COLOR, B.DEPTH, B.COLOR_INFO, B.DEPTH_INFO, B.IMU, B.ODOM, "/tf", "/tf_static"]
    for i, t in enumerate(topics, 1):
        db.execute("INSERT INTO topics VALUES (?,?,?,?,?,?)", (i, t, "x", "cdr", "", ""))
    tid = {t: i for i, t in enumerate(topics, 1)}
    rows = []
    for k in range(n):
        t = T0 + k * 66_666_666
        other = calib_at is not None and k >= calib_at
        msgs = {B.COLOR: b"\x01" * 2000, B.DEPTH: b"\x02" * depth_bytes,
                B.COLOR_INFO: cdr_camera_info(t, *((640, 480, 380.0) if other else ())),
                B.DEPTH_INFO: cdr_camera_info(t), B.ODOM: b"\x03" * 700, "/tf": b"\x04" * 100}
        for name, data in msgs.items():
            if name not in drop:
                rows.append((tid[name], t + (3_000_000 if name == B.DEPTH else 0), data))
        if B.IMU not in drop:
            rows += [(tid[B.IMU], t + j * 5_000_000, b"\x05" * 300) for j in range(10)]
    db.executemany("INSERT INTO messages (topic_id, timestamp, data) VALUES (?,?,?)", rows)
    db.commit()
    db.close()


def write_session(root, name="s1", bag=True, obs=True, mesh=True, **kw):
    p = root / name
    p.mkdir(parents=True)
    if obs:
        o = p / "observations"
        (o / "rgb").mkdir(parents=True)
        with open(o / "frames.jsonl", "w") as f:
            for k in range(0, 60, 3):
                (o / "rgb" / f"{k:08d}.png").write_bytes(b"png" * 50)
                f.write(json.dumps({"frame_id": k, "timestamp_ns": T0 + k * 66_666_666, "rgb_path": f"rgb/{k:08d}.png",
                                    "world_T_sensor": {"t": [k * 0.1, 0, 1.2], "q_wxyz": [1, 0, 0, 0]}}) + "\n")
        (o / "trajectory_nodes.csv").write_text("node_id,timestamp_ns,x,y,z\n0,%d,0,0,1.2\n" % T0)
        (o / "camera_calib.json").write_text(json.dumps(CALIB))
    if mesh:
        hb = p / "rebuilt/levelled/hydra/backend"
        hb.mkdir(parents=True)
        (hb / "mesh.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 5000\nend_header\n"
                                      + b"\0" * 1000)
        (hb / "dsg_with_mesh.json").write_text("{}")
    if bag:
        write_bag(p / "bag", **kw)
    return p


def ok(r):
    return {t: v["ok"] for t, v in r["tasks"].items()}


def test_whole_session_is_usable_for_every_task(tmp_path):
    r = B.validate_bundle(write_session(tmp_path))
    assert ok(r) == {"can_observe": True, "can_align_mesh": True, "can_rebuild_hydra": True, "can_build_loc_db": True}
    assert r["rgbd_in_sync"] == 60 and r["frames"] == {"all": 20, "posed": 20}
    assert len(r["calibrations"]) == 1 and r["calibrations"][0]["buildable"] and "split" not in r


def test_db_only_bundle_blocks_every_task(tmp_path):
    """A localization database alone (no keyframes, no mesh, no bag): stored, usable for nothing, each with a reason."""
    p = tmp_path / "s_db"
    (p / "rtabmap").mkdir(parents=True)
    (p / "rtabmap/rtabmap.db").write_bytes(b"SQLite format 3\0" + b"\0" * 100)
    r = B.validate_bundle(p)
    assert not any(ok(r).values())
    assert all(v["why"] for v in r["tasks"].values())
    assert "메쉬" in " ".join(r["tasks"]["can_align_mesh"]["why"])


def test_empty_depth_bag_blocks_rebuild_and_loc_db(tmp_path):
    """Depth declared but empty images (or no message at all): keyframes still serve observing and the mesh aligning."""
    r = B.validate_bundle(write_session(tmp_path, depth_bytes=0))
    assert ok(r) == {"can_observe": True, "can_align_mesh": True, "can_rebuild_hydra": False, "can_build_loc_db": False}
    assert "aligned_depth_to_color/image_raw: 영상 내용이 비어 있음" in r["tasks"]["can_rebuild_hydra"]["why"][0]
    r = B.validate_bundle(write_session(tmp_path, "s2", drop=(B.DEPTH,)))
    assert not ok(r)["can_rebuild_hydra"] and "메시지 없음" in " ".join(r["tasks"]["can_build_loc_db"]["why"])
    r = B.validate_bundle(write_session(tmp_path, "s3", drop=(B.IMU,)))
    assert not ok(r)["can_rebuild_hydra"] and ok(r)["can_build_loc_db"]  # build_map.sh does not use the IMU


def test_calibration_change_splits_the_session(tmp_path):
    """Another camera_info from frame 30 on: two intervals; only the one of camera_calib.json is buildable, and the
    keyframes of the other are counted."""
    r = B.validate_bundle(write_session(tmp_path, calib_at=30))
    c = r["calibrations"]
    assert [x["width"] for x in c] == [848, 640] and [x["buildable"] for x in c] == [True, False]
    assert c[0]["frames"] == 10 and c[1]["frames"] == 10 and c[0]["calibration_id"] != c[1]["calibration_id"]
    assert "split" in r and "10개 제외" in r["split"]


def test_camera_info_decodes_a_real_message_layout():
    c = B.parse_camera_info(cdr_camera_info(T0 + 123))
    assert c["stamp"] == T0 + 123 and (c["width"], c["height"]) == (848, 480) and c["k"][0] == pytest.approx(FX)
    assert c["model"] == "plumb_bob" and c["d"] == [0.0] * 5


# ------------------------------------------------------------ upload
@pytest.fixture
def server(tmp_path):
    d = object.__new__(S.Demo)
    d.idx, d.agent, d.log, d.shared = {}, {}, None, {}
    d.team, d.tokens = Team(Store(str(tmp_path / "state.sqlite")), team_code="5555"), {}
    d.sessions_dir = str(tmp_path / "srv")
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    tok = {n: d.team.join(n, r, "5555")["token"] for n, r in (("A", "leader"), ("B", "member"))}
    yield d, f"http://127.0.0.1:{h.server_address[1]}", tok
    h.shutdown()


def get(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def test_upload_goes_on_after_a_cut_and_is_judged(tmp_path, server):
    d, base, tok = server
    p = write_session(tmp_path / "dev", depth_bytes=0)
    man = U.make_manifest(p, "B")
    bagf = "bag/bag_0.db3"
    assert bagf in man["files"] and "observations/frames.jsonl" in man["files"]
    b = U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": man})
    uid = b["upload_id"]
    data = (p / bagf).read_bytes()
    q = f"token={tok['B']}&path={bagf}"
    # half the bag, then the link drops
    r = U._req("PUT", f"{base}/api/sessions/{uid}?{q}&offset=0", data=data[: len(data) // 2])
    assert r == {"api_version": S.API_VERSION, "status": "ok", "committed": len(data) // 2, "done": False}
    # a piece at another offset writes nothing and says where to go on
    r = U._req("PUT", f"{base}/api/sessions/{uid}?{q}&offset=0", data=data[:100])
    assert r["status"] == "conflict" and r["committed"] == len(data) // 2
    # done before everything is there: not stored
    assert U._req("POST", f"{base}/api/sessions/{uid}/done", {"token": tok["B"]})["status"] == "incomplete"
    # someone else's upload
    r = U._req("PUT", f"{base}/api/sessions/{uid}?token={tok['A']}&path={bagf}&offset={len(data) // 2}", data=b"x")
    assert r["status"] == "unauthorized"
    # the device starts again: the same upload, the bag from its middle
    b2 = U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": man})
    assert b2["upload_id"] == uid and b2["manifest_revision"] == 1
    assert {f["path"]: f["committed"] for f in b2["files"]}[bagf] == len(data) // 2
    out = U.upload(p, base, tok["B"], man, chunk=1 << 16, log=lambda s: None)
    assert out["status"] == "ok" and out["stored"] is True
    # stored and usable apart: the depth is empty
    assert {t: v["ok"] for t, v in out["tasks"].items()} == {
        "can_observe": True, "can_align_mesh": True, "can_rebuild_hydra": False, "can_build_loc_db": False}
    srv = tmp_path / "srv/B" / p.name
    assert (srv / bagf).read_bytes() == data and json.loads((srv / "manifest.json").read_text()) == man
    assert not list(srv.rglob("*.part"))
    ups = get(f"{base}/api/sessions?token={tok['A']}")["uploads"]  # the leader sees B's upload and its judgement
    assert ups[0]["user"] == "B" and ups[0]["state"] == "stored" and ups[0]["tasks"]["can_observe"]["ok"]
    assert get(f"{base}/api/sessions?token={tok['B']}")["uploads"][0]["upload_id"] == uid


def test_bad_hash_is_sent_again_and_bag_later_is_a_new_revision(tmp_path, server):
    d, base, tok = server
    p = write_session(tmp_path / "dev")
    man = U.make_manifest(p, "B", bag=False)  # keyframes, poses and mesh first
    assert not any(f.startswith("bag/") for f in man["files"])
    f = "observations/camera_calib.json"
    b = U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": man})
    uid, real = b["upload_id"], (p / f).read_bytes()
    r = U._req("PUT", f"{base}/api/sessions/{uid}?token={tok['B']}&path={f}&offset=0", data=b"X" * len(real))
    assert r["status"] == "bad_hash" and r["committed"] == 0
    r = U._req("PUT", f"{base}/api/sessions/{uid}?token={tok['B']}&path=../../etc&offset=0", data=b"x")
    assert r["status"] == "rejected"
    out = U.upload(p, base, tok["B"], man, log=lambda s: None)
    assert out["stored"] and out["tasks"]["can_observe"]["ok"] and not out["tasks"]["can_rebuild_hydra"]["ok"]
    assert "bag 없음" in out["tasks"]["can_rebuild_hydra"]["why"][0]
    # the session is taken into a rebuild: the bag is sent too; the files already there are not sent again
    man2 = U.make_manifest(p, "B")
    b = U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": man2})
    assert b["upload_id"] == uid and b["manifest_revision"] == 2 and [x["path"] for x in b["files"]] == ["bag/bag_0.db3"]
    out = U.upload(p, base, tok["B"], man2, log=lambda s: None)
    assert out["manifest_revision"] == 2 and all(v["ok"] for v in out["tasks"].values())


def test_manifest_paths_must_stay_in_the_session(server):
    d, base, tok = server
    bad = {"schema_version": 1, "session_id": "s", "files": {"../x": {"size": 1, "sha256": "0" * 64}}}
    assert U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": bad})["status"] == "rejected"
    bad = {"schema_version": 1, "session_id": "../s", "files": {}}
    assert U._req("POST", f"{base}/api/sessions", {"token": tok["B"], "manifest": bad})["status"] == "rejected"
    assert U._req("POST", f"{base}/api/sessions", {"manifest": bad})["status"] == "unauthorized"
