"""What a recorded session can be used for (design 4.1): judged per task from what is really in it, not from the file
list. Stored and usable are told apart: a bundle may be whole on the server and still unusable for a task.

  can_observe        keyframe RGB(-D) images with poses (frames.jsonl) and the camera calibration
  can_align_mesh     a session mesh (mesh.ply, levelled) with its scene graph and the poses: the input of align_sessions.py
                     (a localization database alone cannot be aligned: there is no such path)
  can_rebuild_hydra  a bag with color, depth and their camera_info, IMU and odometry, messages really in it (not an
                     empty topic, not empty images), color and depth frames in sync, + frames.jsonl, trajectory_nodes.csv
  can_build_loc_db   a bag with RGB-D, odometry and TF (scripts/build_map.sh)

The bag (ROS 2 sqlite3, bag/*.db3) is read without ROS: the topic table, message counts, a sample of messages, and the
camera_info messages, decoded here (CDR), to find calibration intervals (6.16): stretches with one resolution, camera
matrix and distortion. A recording whose calibration changes is split there; only the interval of the calibration the
frames were written with (camera_calib.json) is buildable, and the frames of other intervals are named.

    python -m vlmbaseline.sessions.bundle <session dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

CAM = "/camera/camera"
COLOR, DEPTH = f"{CAM}/color/image_raw", f"{CAM}/aligned_depth_to_color/image_raw"
COLOR_INFO, DEPTH_INFO = f"{CAM}/color/camera_info", f"{CAM}/aligned_depth_to_color/camera_info"
IMU, ODOM = f"{CAM}/imu", "/rtabmap/odom"
NEED = {"can_rebuild_hydra": (COLOR, DEPTH, COLOR_INFO, DEPTH_INFO, IMU, ODOM),
        "can_build_loc_db": (COLOR, COLOR_INFO, DEPTH, ODOM)}
MIN_IMAGE_BYTES = 1000  # an Image message smaller than this has no pixels (an empty depth stream)
SYNC_NS = 20_000_000  # color and depth frames this close are one RGB-D frame
MIN_SYNC = 10  # in-sync RGB-D frames wanted among the first ones sampled
SAMPLE = 200
MIN_MESH_VERTICES = 1000
MAP_DIRS = ("rebuilt/levelled", "levelled", ".")  # where a session keeps its (levelled) map, best first


def parse_camera_info(b):
    """sensor_msgs/CameraInfo from its CDR bytes: stamp, frame, width, height, distortion model, D, K."""
    o = 4  # after the encapsulation header; alignment is counted from here

    def al(n):
        nonlocal o
        o += (-(o - 4)) % n

    def u32():
        nonlocal o
        al(4)
        v = struct.unpack_from("<I", b, o)[0]
        o += 4
        return v

    def text():
        nonlocal o
        n = u32()
        v = b[o:o + max(0, n - 1)].decode(errors="replace")
        o += n
        return v

    def f64(n):
        nonlocal o
        al(8)
        v = struct.unpack_from(f"<{n}d", b, o)
        o += 8 * n
        return v

    sec, nsec = u32(), u32()
    frame = text()
    h, w = u32(), u32()
    model = text()
    nd = u32()
    d = f64(nd) if nd else ()
    k = f64(9)
    return {"stamp": sec * 1_000_000_000 + nsec, "frame": frame, "width": w, "height": h, "model": model,
            "d": [round(v, 6) for v in d], "k": [round(v, 4) for v in k]}


def calib_id(c):
    """One calibration as a short id: resolution, camera matrix, distortion (6.16 calibrations/<id>.json)."""
    key = json.dumps([c["width"], c["height"], c["k"], c["d"], c["model"]])
    return "c" + hashlib.sha256(key.encode()).hexdigest()[:10]


class Bag:
    """A ROS 2 sqlite3 bag, read only."""

    def __init__(self, path):
        dbs = sorted(Path(path).glob("*.db3"))
        if not dbs:
            raise FileNotFoundError(f"no .db3 in {path}")
        self.dbs = [sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True) for p in dbs]
        self.topics = {}
        for db in self.dbs:
            for tid, name, typ in db.execute("SELECT id, name, type FROM topics"):
                self.topics.setdefault(name, []).append((db, tid))

    def count(self, topic):
        if not hasattr(self, "_n"):  # one pass over the messages for every topic
            self._n = {}
            for db in self.dbs:
                for t, n in db.execute("SELECT topic_id, COUNT(*) FROM messages GROUP BY topic_id"):
                    self._n[(id(db), t)] = n
        return sum(self._n.get((id(db), t), 0) for db, t in self.topics.get(topic, []))

    def sample(self, topic, n=SAMPLE):
        """(timestamp, size) of the first n messages of a topic."""
        out = []
        for db, t in self.topics.get(topic, []):
            out += db.execute("SELECT timestamp, length(data) FROM messages WHERE topic_id=? ORDER BY id LIMIT ?",
                              (t, n - len(out))).fetchall()
            if len(out) >= n:
                break
        return out

    def messages(self, topic):
        for db, t in self.topics.get(topic, []):
            yield from db.execute("SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY id", (t,))


def calibration_intervals(bag, topic=COLOR_INFO):
    """[(calibration id, calibration, first ns, last ns, messages)]: the runs of one calibration, in time order."""
    runs = []
    for ts, data in bag.messages(topic):
        try:
            c = parse_camera_info(data)
        except (struct.error, UnicodeDecodeError):
            continue
        cid = calib_id(c)
        if runs and runs[-1][0] == cid:
            runs[-1][3], runs[-1][4] = ts, runs[-1][4] + 1
        else:
            runs.append([cid, {k: c[k] for k in ("width", "height", "model", "k", "d", "frame")}, ts, ts, 1])
    return [tuple(r) for r in runs]


def _mesh_vertices(ply):
    with open(ply, "rb") as f:
        for _ in range(50):
            line = f.readline().decode(errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[2])
            if line == "end_header":
                break
    return 0


def _frames(obs):
    out = []
    with open(obs / "frames.jsonl") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def validate_bundle(path):
    """{tasks: {task: {ok, why: [...]}}, calibrations: [...], frames: {...}, topics: {...}}."""
    p = Path(path)
    obs = p / "observations"
    why = {t: [] for t in ("can_observe", "can_align_mesh", "can_rebuild_hydra", "can_build_loc_db")}
    out = {"session": p.name, "topics": {}, "calibrations": [], "frames": {}}
    frames, calib = [], None
    if not (obs / "frames.jsonl").is_file():
        for t in why:
            if t != "can_build_loc_db":
                why[t].append("observations/frames.jsonl 없음")
    else:
        frames = _frames(obs)
        posed = [f for f in frames if f.get("world_T_sensor")]
        imgs = [f for f in posed if f.get("rgb_path")]
        out["frames"] = {"all": len(frames), "posed": len(posed)}
        missing = [f["rgb_path"] for f in imgs[:: max(1, len(imgs) // 20)] if not (obs / f["rgb_path"]).is_file()]
        if not imgs:
            why["can_observe"].append("자세가 있는 키프레임 영상 없음")
        if missing:
            why["can_observe"].append(f"키프레임 영상 파일 없음 (예: {missing[0]})")
        try:
            calib = json.loads((obs / "camera_calib.json").read_text())["sensors"]["camera"]
        except (OSError, ValueError, KeyError):
            why["can_observe"].append("camera_calib.json 없음")
        if not (obs / "trajectory_nodes.csv").is_file():
            why["can_rebuild_hydra"].append("trajectory_nodes.csv 없음")
    mesh_dir = next((d for d in MAP_DIRS if (p / d / "hydra/backend/mesh.ply").is_file()), None)
    if mesh_dir is None:
        why["can_align_mesh"].append("세션 메쉬(hydra/backend/mesh.ply) 없음")
    else:
        hb = p / mesh_dir / "hydra/backend"
        out["mesh"] = {"dir": mesh_dir, "vertices": _mesh_vertices(hb / "mesh.ply")}
        if out["mesh"]["vertices"] < MIN_MESH_VERTICES:
            why["can_align_mesh"].append(f"메쉬 점이 {out['mesh']['vertices']}개뿐")
        if not (hb / "dsg_with_mesh.json").is_file():
            why["can_align_mesh"].append("씬그래프(dsg_with_mesh.json) 없음")
    try:
        bag = Bag(p / "bag")
    except (FileNotFoundError, sqlite3.Error) as e:
        for t in NEED:
            why[t].append(f"bag 없음 ({e})")
        bag = None
    if bag is not None:
        for t in sorted({x for ts in NEED.values() for x in ts}):
            n = bag.count(t)
            s = bag.sample(t, 20)
            empty = t in (COLOR, DEPTH) and s and max(sz for _, sz in s) < MIN_IMAGE_BYTES
            out["topics"][t] = {"messages": n, "empty": bool(empty)}
            for task, need in NEED.items():
                if t in need and (n == 0 or empty):
                    why[task].append(f"{t}: " + ("메시지 없음" if n == 0 else "영상 내용이 비어 있음"))
        c, d = [ts for ts, _ in bag.sample(COLOR)], [ts for ts, _ in bag.sample(DEPTH)]
        sync = sum(1 for t in c if d and min(abs(t - x) for x in d) <= SYNC_NS) if c and d else 0
        out["rgbd_in_sync"] = sync
        if c and d and sync < MIN_SYNC:
            for task in NEED:
                why[task].append(f"색·깊이 프레임이 맞는 것이 처음 {len(c)}개 중 {sync}개")
        runs = calibration_intervals(bag)
        ref = None
        if calib:
            ref = next((r[0] for r in runs if r[1]["width"] == calib["width"] and r[1]["height"] == calib["height"]
                        and abs(r[1]["k"][0] - calib["fx"]) < 0.01 and abs(r[1]["k"][4] - calib["fy"]) < 0.01), None)
        ref = ref or (runs[0][0] if runs else None)
        for cid, c_, t0, t1, n in runs:
            fr = [f for f in frames if t0 <= int(f["timestamp_ns"]) <= t1]
            out["calibrations"].append({"calibration_id": cid, **c_, "first_ns": t0, "last_ns": t1, "messages": n,
                                        "frames": len(fr), "buildable": cid == ref})
        if len({r[0] for r in runs}) > 1:
            other = sum(c["frames"] for c in out["calibrations"] if not c["buildable"])
            out["split"] = f"보정이 {len({r[0] for r in runs})}가지: {ref} 구간만 빌드, 다른 보정의 프레임 {other}개 제외"
    out["tasks"] = {t: {"ok": not w, "why": w} for t, w in why.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    a = ap.parse_args()
    r = validate_bundle(a.session)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
