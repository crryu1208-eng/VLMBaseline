"""Field-test tools: battery / heat readings (demo/sysmon.py), floor marks (Demo.mark), the walk report."""
import csv
import json
import threading
import time
from datetime import datetime

from vlmbaseline.demo import server as S
from vlmbaseline.demo import sysmon
from vlmbaseline.live import walk_report as W


def write(p, sub, **files):
    d = p / sub
    d.mkdir()
    for k, v in files.items():
        (d / k).write_text(v)


def test_battery_and_cpu_temp_from_sys(tmp_path):
    ps = tmp_path / "ps"
    ps.mkdir()
    write(ps, "BAT0", type="Battery\n", capacity="83\n", power_now="21500000\n")
    write(ps, "AC0", type="Mains\n", online="0\n")
    assert sysmon.battery(ps) == {"battery_pct": 83.0, "battery_w": 21.5, "on_ac": False}
    hw = tmp_path / "hw"
    hw.mkdir()
    write(hw, "hwmon0", name="acpitz\n", temp1_input="99000\n")
    write(hw, "hwmon1", name="coretemp\n", temp1_input="61000\n", temp2_input="72000\n")
    assert sysmon.cpu_temp(hw) == 72.0
    assert sysmon.cpu_temp(tmp_path / "none") is None


def test_sysmon_logs_until_stopped():
    got = []
    stop = sysmon.start(lambda k, **kw: got.append(k), every=0.05)
    time.sleep(0.2)
    stop.set()
    assert got and set(got) == {"sys"}


def demo():
    d = object.__new__(S.Demo)
    d.idx, d.log, d.live = {"lab": None}, None, {}
    d.shared = {"lab": S.Shared("lab")}
    d.lock = threading.Lock()
    return d


def test_mark_keeps_the_live_pose_and_its_state():
    d = demo()
    assert d.mark("lab", "A") == {"label": "A", "pose": None, "state": None, "age_s": None}
    d.live[("lab", S.ME)] = {"t": time.time(), "localized": True, "uncertain": False, "pose": [1.0, 2.0, 0.5]}
    assert d.mark("lab", "A")["state"] == "ok"
    d.live[("lab", S.ME)].update(uncertain=True, why="jump")
    assert d.mark("lab", "A")["state"] == "uncertain:jump"
    d.live[("lab", S.ME)]["t"] -= 10
    assert d.mark("lab", "A")["state"] == "lost"


def ev(t, kind, **kw):
    return {"t": datetime.fromtimestamp(1_800_000_000 + t).isoformat(timespec="milliseconds"), "kind": kind,
            "scene": "lab", **kw}


def session():
    return [ev(0, "start"),
            ev(0, "sys", battery_pct=90, on_ac=False, cpu_c=60, gpu_c=55, gpu_w=40),
            ev(1, "live", state="searching"),
            ev(5, "live", state="ok", pose=[0, 0, 0]),
            ev(6, "mark", label="A", pose=[0.0, 0.0, 0], state="ok"),
            ev(20, "stt", text="여기서 출구 어디야", sec=0.4),
            ev(22, "ask", q="여기서 출구 어디야", answer="왼쪽입니다.", tools=[{"tool": "exits"}], sec=1.5),
            ev(23, "follow_start", goal="exit"),
            ev(24, "say", text="왼쪽으로 도세요.", why="follow"),
            ev(30, "live", state="uncertain:jump"),
            ev(31, "say", text="위치가 정확하지 않아 잠시 멈춥니다.", why="hold"),
            ev(34, "live", state="ok"),
            ev(50, "live", state="ok", gap_s=6.0),  # nothing came for 6 s before this
            ev(60, "mark", label="A", pose=[0.3, 0.4, 0], state="ok"),
            ev(61, "mark", label="B", pose=[5.0, 0.0, 0], state="uncertain:far"),
            ev(65, "arrived", goal="exit"),
            ev(3600, "sys", battery_pct=70, on_ac=False, cpu_c=80, gpu_c=70, gpu_w=60)]


def load(tmp_path, E):
    p = tmp_path / "demo.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in E))
    return W.load(p)


def test_report(tmp_path):
    E = load(tmp_path, session())
    r = W.report(E)
    pw = r["power"]
    assert pw["battery_start_end"] == [90, 70] and pw["battery_pct_per_hour"] == 20.0
    assert pw["cpu_c_max"] == 80 and pw["gpu_w_mean"] == 50.0 and pw["on_ac"] == [False]
    pos = r["position"]
    assert pos["first_trusted_s"] == 4.0
    # untrusted: searching 1-5, uncertain 30-34, lost 44-50; trusted until the end of the log
    assert pos["untrusted_stretches"] == 3 and pos["kinds"] == {"searching": 1, "uncertain": 1, "lost": 1}
    assert pos["recovery_s"]["max"] == 6.0 and not pos["ended_untrusted"]
    assert abs(pos["trusted_share"] - (3599 - 14) / 3599) < 1e-3
    mk = {m["mark"]: m for m in r["marks"]["marks"]}
    assert mk["A"]["spread_m"] == 0.5 and "spread_m" not in mk["B"] and r["marks"]["pressed_untrusted"] == 1
    q = r["questions"]
    assert q["asked"] == 1 and q["spoken"] == 1 and q["speech_end_to_answer_s"]["max"] == 2.4
    g = r["guidance"]
    assert g["started"] == 1 and g["arrived"] == 1 and g["said"] == {"follow": 1, "hold": 1}


def test_sheet_round_trip(tmp_path):
    E = load(tmp_path, session())
    p = tmp_path / "sheet.csv"
    assert W.sheet(E, p) == 3
    R = list(csv.DictReader(open(p)))
    assert [r["kind"] for r in R] == ["question", "say:follow", "say:hold"]
    R[0].update(heard_ok="y", intent_ok="y", target_ok="n")
    R[1]["wrong"] = "y"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, W.SHEET)
        w.writeheader()
        w.writerows(R)
    assert W.scored(p) == {"heard_ok": "1/1", "intent_ok": "1/1", "target_ok": "0/1", "wrong_guidance": "1/2"}


def test_camera_from_a_walk_dir(tmp_path):
    (tmp_path / "odom.log").write_text("Odom: quality=10, update time=0.030000s\nOdom: update time=0.080000s\n")
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps({"k": "o", "t": int(i * 1e9 / 15)}) + "\n"
                                                for i in range(16)) + '{"k": "lost", "t": 1100000000}\n')
    (tmp_path / "poses.jsonl").write_text('{"pose": [0, 0, 0]}\n{"pose": [2, 0, 0]}\n{"localized": false}\n')
    c = W.camera(tmp_path)
    assert c["odom_ms"]["max"] == 80.0 and c["odom_over_frame"] == "1/2" and c["odom_lost"] == 1
    assert c["pose_updates"] == "2/3 localized" and c["jumps_over_1m"] == 1
