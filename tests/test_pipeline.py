"""Stage 7: the after-mission flow as one resumable run (maps/pipeline.py). The container steps (alignment, merge,
export, localization replay) are stood in for by a runner that writes what they write; the steps on this computer
(judging the bundles, choosing the accepted sessions, identities, augmentation, carrying decisions, the package, the
localization benchmark of a real replay, the gate) run for real."""
import json
import shutil
from pathlib import Path

import pytest

from tests.test_identity import make_export
from tests.test_maps import ALIGN, AUG, fake_db
from tests.test_sessions import write_session
from vlmbaseline.maps import identity
from vlmbaseline.maps.package import build, verify
from vlmbaseline.maps.pipeline import Pipeline
from vlmbaseline.scene import load_export

POSES = Path("outputs/live/self_lab03_poses.jsonl")  # lab_03 replayed and localized in its own map (2 Hz)


class Fake:
    """Writes the outputs of the container steps; counts the calls; fails a step once if asked."""

    def __init__(self, root, fail=(), work=None):
        self.root, self.calls, self.fail, self.work = root, [], set(fail), work

    def __call__(self, step, cmd):
        self.calls.append(step.name)
        if step.name in self.fail:
            self.fail.discard(step.name)
            return 1
        out = Path(step.outputs[0])
        if step.name.startswith(("align:", "realign:")):
            rep = out if step.name.startswith("align:") else out.parents[1] / "alignment_report.json"
            rep.parent.mkdir(parents=True, exist_ok=True)
            ok = "held" not in step.name and "picked" not in step.name
            forced = "--candidate" in cmd
            T = [[[1, 0, 0, 0], [0, 1, 0, dy], [0, 0, 1, 0], [0, 0, 0, 1]] for dy in (0.0, 3.0)]
            rep.write_text(json.dumps({"decision": "accept" if ok else "hold",
                                       "chosen": 0 if ok else (int(cmd.split("--candidate ")[1].split()[0]) if forced else None),
                                       "forced": forced, "reason": None if ok else "poor fit: best candidate r2s_inlier 0.6 < 0.7",
                                       "candidates": [{"ref_T_session": t, "same_as": None} for t in T]}))
            if forced:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("")
        elif step.name.startswith("evidence:"):
            # the session's own trajectory, and its bag localized where candidate #1 puts it ('picked') or nowhere
            n = step.name.split(":")[1]
            fr = Path(self.work) / "sessions" / n / "rebuilt/levelled/observations"
            fr.mkdir(parents=True, exist_ok=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            frames, poses = [], []
            for k in range(40):
                t = 10**18 + k * 500_000_000
                frames.append({"status": "written", "timestamp_ns": t,
                               "world_T_sensor": {"t": [k * 0.3, 0.0, 1.2], "q_wxyz": [1, 0, 0, 0]}})
                poses.append({"stamp_ns": t, "pose": [k * 0.3, 3.0, 0.0] if n == "picked" else None, "since_loc_s": 0.0})
            (fr / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frames))
            out.write_text("".join(json.dumps(r) + "\n" for r in poses))
        elif step.name == "merge":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}")
        elif step.name == "export":
            ex = out.parents[2]
            shutil.rmtree(ex, ignore_errors=True)
            shutil.rmtree(ex.parent / f"{ex.name}-aug", ignore_errors=True)
            make_export(ex, 2000, 7)
        elif step.name.startswith("regress:"):
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(POSES, out)
        return 0


@pytest.fixture
def setup(tmp_path):
    if not (ALIGN.exists() and (AUG / "areas_vlm.json").exists() and POSES.exists()):
        pytest.skip("no lab_03 alignment / augmentation / replay")
    maps = tmp_path / "maps"
    ex = tmp_path / "ex-v1"
    make_export(ex, 1000, 1)
    fake_db(tmp_path / "db", [n["id"] for n in json.loads(ALIGN.read_text())["nodes"]])
    (tmp_path / "id1.json").write_text(json.dumps(identity.first(load_export(ex), "lab_03-v1")))
    build(maps, "lab_03-v1", tmp_path / "db", ALIGN, ex, tmp_path / "ex-v1-aug", identity=tmp_path / "id1.json")
    rec = tmp_path / "rec"
    sessions = [write_session(rec, "acc"), write_session(rec, "held"), write_session(rec, "bad", depth_bytes=0)]
    ref = write_session(rec, "lab_03")
    cfg = {"candidate": "lab_03-v2", "scene": "lab_03", "work": str(tmp_path / "work"), "maps": str(maps),
           "base": "lab_03-v1", "reference": {"session": str(ref), "map": "rebuilt/levelled"},
           "sessions": [str(s) for s in sessions], "walks": [str(ref / "bag")], "align": str(ALIGN),
           "db": str(tmp_path / "db"), "mounts": [[str(tmp_path), "/root/data"]]}
    return cfg, tmp_path


def test_from_uploads_to_a_gated_candidate(setup):
    cfg, tmp = setup
    fake = Fake(tmp, work=cfg["work"])
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert all(r["state"] == "done" for r in st["steps"].values()), st["steps"]
    work = Path(cfg["work"])
    j = json.loads((work / "judge.json").read_text())
    assert [Path(s).name for s in j["usable"]] == ["acc", "held"] and not j["sessions"]["bad"]["usable"]
    assert "영상 내용이 비어 있음" in " ".join(j["sessions"]["bad"]["why"])
    assert fake.calls == ["align:acc", "align:held", "evidence:held", "merge", "export", "regress:0"]
    acc = json.loads((work / "accepted.json").read_text())
    # held, and its bag found nowhere in the base version's map: no evidence for a candidate, stays held
    assert acc["accepted"] == ["acc"] and "poor fit" in acc["held"]["held"] and "위치 찾기 근거" in acc["held"]["held"]
    merge = st["steps"]["merge"]["command"]
    assert "/root/data/work/sessions/acc:" in merge and "held" not in merge  # a held session is not merged
    pkg = Path(cfg["maps"]) / "lab_03-v2"
    assert verify(pkg) == []
    ident = json.loads((pkg / "identity.json").read_text())
    assert ident["base"] == "lab_03-v1" and ident["counts"] == {"keep": 122}
    aug = json.loads((work / "augmented/summary.json").read_text())
    assert aug["objects_to_describe"] == 2 and aug["objects_kept"] == 120  # the two lab_03 never described
    assert aug["areas"] > 0 and aug["areas_to_describe"] == 0  # same floor: every area keeps its name
    g = json.loads((pkg / "gate.json").read_text())
    loc = next(c for c in g["checks"] if c["check"] == "localization")
    assert g["ok"] and loc["ok"] and loc["result"]["walks"][0]["localized"].endswith(f"/{loc['result']['walks'][0]['updates']}")
    assert next(c for c in g["checks"] if c["check"] == "alignment")["ok"]
    qb = next(c for c in g["checks"] if c["check"] == "query_bench")  # same objects, same floor: same answers
    assert qb["ok"] and qb["result"]["summary"]["guide"]["agree"] == "122/122"


def test_a_failed_step_is_taken_up_where_it_stopped(setup):
    cfg, tmp = setup
    fake = Fake(tmp, fail={"export"}, work=cfg["work"])
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert st["steps"]["export"]["state"] == "failed" and "package" not in st["steps"]
    assert fake.calls == ["align:acc", "align:held", "evidence:held", "merge", "export"]
    fake.calls.clear()
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert fake.calls == ["export", "regress:0"]  # alignment and merge not done again
    assert all(r["state"] == "done" for r in st["steps"].values())
    fake.calls.clear()
    Pipeline(cfg, fake).run(log=lambda s: None)
    assert fake.calls == []  # nothing changed: nothing runs
    # a new session uploaded: judged, and everything from there done again
    cfg2 = dict(cfg, sessions=cfg["sessions"] + [str(write_session(tmp / "rec", "acc2"))])
    st = Pipeline(cfg2, fake).run(log=lambda s: None)
    # (every step after one that runs runs again: the merge needs all of them; but the walks are replayed only when
    # the localization map changed, and here it is a given one)
    assert fake.calls == ["align:acc", "align:held", "evidence:held", "align:acc2", "merge", "export"]
    assert json.loads((Path(cfg["work"]) / "accepted.json").read_text())["accepted"] == ["acc", "acc2"]


def test_the_next_version_starts_from_the_previous_work_folder(setup):
    """Each version its own work folder: the next one starts from a copy of the previous one's, so only what its
    configuration changes runs (here the name: the host steps from the identities on, no container step)."""
    cfg, tmp = setup
    fake = Fake(tmp, work=cfg["work"])
    Pipeline(cfg, fake).run(log=lambda s: None)
    fake.calls.clear()
    old = Path(cfg["work"])
    cfg3 = dict(cfg, candidate="lab_03-v3", work=str(tmp / "work3"), start_from=str(old))
    said = []
    fake3 = Fake(tmp, work=cfg3["work"])
    st = Pipeline(cfg3, fake3).run(log=said.append)
    assert any("앞 작업 폴더 work에서 가져왔습니다" in s for s in said)
    assert all(r["state"] == "done" for r in st["steps"].values()), st["steps"]
    new = Path(cfg3["work"])
    ran = [s.split()[1] for s in said if s.startswith("-> ")]
    # (the walk is not replayed: same localization map; stage 12)
    assert ran[0] == "identity" and fake3.calls == []
    assert st["started_from"] == str(old.resolve()) and st["cfg"]["candidate"] == "lab_03-v3"
    for f in new.rglob("*"):  # nothing points back into the previous folder
        if f.is_symlink():
            assert f.exists() and old.resolve() not in f.resolve().parents, f
        elif f.is_file() and "logs" not in f.parts and f.suffix in (".json", ".jsonl"):
            t = f.read_text()
            assert str(old) + "/" not in t and "/root/data/work/" not in t, f
    assert json.loads((Path(cfg["maps"]) / "lab_03-v3/gate.json").read_text())["ok"]
    assert json.loads((old / "pipeline.json").read_text())["cfg"]["candidate"] == "lab_03-v2"  # the old one kept
    fake3 = Fake(tmp, work=cfg3["work"])
    Pipeline(cfg3, fake3).run(log=lambda s: None)
    assert fake3.calls == []


def test_nothing_aligned_makes_no_candidate(setup):
    cfg, tmp = setup
    cfg = dict(cfg, sessions=[s for s in cfg["sessions"] if "held" in s or "bad" in s])
    fake = Fake(tmp, work=cfg["work"])
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert st["steps"]["choose"]["state"] == "failed" and "정합된 세션이 없습니다" in st["steps"]["choose"]["error"]
    assert fake.calls == ["align:held", "evidence:held"] and not (Path(cfg["maps"]) / "lab_03-v2").exists()


def test_a_held_session_the_localization_agrees_with_is_aligned(setup):
    """Design 5 (1): 'picked' is held (poor fit) with two candidates 3 m apart; its own bag, localized in the base
    version's map, lies where candidate #1 puts its trajectory: realigned with #1 and merged, the gate says by what."""
    cfg, tmp = setup
    cfg = dict(cfg, sessions=[str(write_session(tmp / "rec", "picked"))])
    fake = Fake(tmp, work=cfg["work"])
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert all(r["state"] == "done" for r in st["steps"].values()), st["steps"]
    assert fake.calls[:3] == ["align:picked", "evidence:picked", "realign:picked"]
    assert "--candidate 1" in st["steps"]["realign:picked"]["command"]
    # (run again, e.g. on a new base version, it clears the earlier alignment first: the tool refuses an existing one)
    assert st["steps"]["realign:picked"]["command"].startswith("rm -rf ") and "aligned_to_lab_03 &&" in \
        st["steps"]["realign:picked"]["command"]
    ev = json.loads((Path(cfg["work"]) / "sessions/picked/evidence.json").read_text())
    assert ev["picked"] == 1 and ev["candidates"][0]["median_m"] == 3.0 and ev["candidates"][1]["median_m"] == 0.0
    assert json.loads((Path(cfg["work"]) / "accepted.json").read_text())["accepted"] == ["picked"]
    g = json.loads((Path(cfg["maps"]) / "lab_03-v2/gate.json").read_text())
    al = next(c for c in g["checks"] if c["check"] == "alignment")
    assert al["ok"] and al["chosen_by"] == "localization" and al["chosen"] == 1
    fake.calls.clear()
    Pipeline(cfg, fake).run(log=lambda s: None)
    assert fake.calls == []  # the realignment changes nothing upstream: a second run does nothing


def test_small_pieces_are_islands_not_places_without_exit():
    """6.13 on the real candidate shape: a piece of 3 places apart from the main graph is an island: nobody is put
    on it, it is no goal, and the gate does not count it as places without an exit (it lists it)."""
    from vlmbaseline.scene import load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export("data/lab_03")
    idx0 = SpatialIndex(s)
    east = sorted(idx0.adj, key=lambda p: -idx0.place[p].center[0])[:3]  # cut off the rest: an island
    s.edges = [e for e in s.edges if (e[0] in east) == (e[1] in east)]
    o = s.objects[0]
    o.place = east[0]  # an object standing there
    idx = SpatialIndex(s)
    assert idx.islands == set(east)
    x, y = idx.place[east[0]].center[:2]
    assert idx._pose_place((x, y, 0.0)) not in idx.islands  # the user is put on the main graph
    idx.set_pose(*idx.place[next(p for p in idx.adj if p not in idx.islands)].center[:2], 0.0)
    r = idx.guide_me(goal=o.symbol)
    assert r.get("island") and not r["reachable"] and "이어지지 않은" in r["error"]


STOP_SCRIPT = r'''
import json, sys, time
from pathlib import Path
from vlmbaseline.maps import pipeline as P
cfg = json.loads(Path(sys.argv[1]).read_text())
kind = sys.argv[2]
p = P.Pipeline(cfg)
p.tools = lambda: None
if kind == "shell":  # a command step: what it started is ended with it
    p.steps = lambda: [P.Step("slow", "host", f"sleep 60 & echo $! > {cfg['work']}/child.pid; wait",
                              outputs=[Path(cfg["work"]) / "never"]),
                       P.Step("after", "host", lambda: None)]
else:  # an in-process step
    p.steps = lambda: [P.Step("slow", "host", lambda: time.sleep(60), outputs=[Path(cfg["work"]) / "never"])]
print("started", flush=True)
st = p.run()
print(json.dumps(st["steps"]), flush=True)
'''


@pytest.mark.parametrize("kind", ["shell", "python"])
def test_a_running_flow_stops(tmp_path, kind):
    import os
    import signal
    import subprocess
    import sys
    import time
    cfg = {"candidate": "c", "scene": "s", "work": str(tmp_path / "w"), "maps": str(tmp_path / "maps"),
           "reference": {"session": str(tmp_path / "ref")}, "sessions": [], "mounts": [[str(tmp_path), "/root/data"]]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    (tmp_path / "s.py").write_text(STOP_SCRIPT)
    proc = subprocess.Popen([sys.executable, str(tmp_path / "s.py"), str(tmp_path / "cfg.json"), kind],
                            stdout=subprocess.PIPE, text=True, cwd=Path(__file__).resolve().parents[1],
                            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])))
    assert proc.stdout.readline().strip() == "started"
    st = tmp_path / "w/pipeline.json"
    for _ in range(100):
        if st.exists() and json.loads(st.read_text())["steps"].get("slow", {}).get("state") == "running" and (
                kind != "shell" or (tmp_path / "w/child.pid").exists()):
            break
        time.sleep(0.1)
    time.sleep(0.3)
    t0 = time.time()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    assert time.time() - t0 < 10
    steps = json.loads(out.strip().splitlines()[-1])
    assert steps["slow"]["state"] == "stopped" and "after" not in steps
    if kind == "shell":  # the command's own children ended too
        pid = int((tmp_path / "w/child.pid").read_text())
        time.sleep(0.2)
        assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]
    assert Pipeline(cfg).busy() is False


def test_which_work_folders_can_go(tmp_path):
    """Stage 12: `pipeline clean` keeps what a next run may need and lists the rest (removed with apply)."""
    import os
    import time
    from vlmbaseline.maps.pipeline import clean
    flows, maps = tmp_path / "flows", tmp_path / "maps"
    flows.mkdir()
    (maps / "published").mkdir(parents=True)

    def flow(name, cand, work, ran=None, start_from=None, t=0):
        c = {"candidate": cand, "work": str(tmp_path / work), "maps": str(maps), "reference": {"session": "x"}}
        if start_from:
            c["start_from"] = str(tmp_path / start_from)
        (flows / f"{name}.json").write_text(json.dumps(c))
        if ran:
            (tmp_path / work).mkdir(exist_ok=True)
            f = tmp_path / work / "pipeline.json"
            f.write_text(json.dumps({"steps": {}, "cfg": dict(c, candidate=ran)}))
            os.utime(f, (t, t))

    def publish(v, t):
        (maps / "published" / v).touch()
        os.utime(maps / "published" / v, (t, t))

    now = time.time()
    flow("v1", "s-v1", "w1", ran="s-v1", t=now - 500)           # published, an older one
    flow("v2", "s-v2", "w2", ran="s-v3", t=now - 300)           # its folder last built v3, which has its own now
    flow("v3", "s-v3", "w3", ran="s-v3", t=now - 200)           # the newest published
    flow("x", "s-x", "wx", ran="s-x", t=now - 400)              # a candidate never published, passed by
    flow("v4", "s-v4", "w4", ran="s-v4", t=now - 50)            # a candidate after the newest
    flow("v5", "s-v5", "w5", start_from="w4")                   # not run yet: starts from w4
    publish("s-v1", now - 450)
    publish("s-v3", now - 100)
    # the server writes when a version was published (its restart rewrites the markers: their file times are not it)
    (maps / "published/s-v1").write_text(repr(now - 450))
    (maps / "published/s-v3").write_text(repr(now - 100))
    for v in ("s-v1", "s-v3"):
        os.utime(maps / "published" / v, (now, now))
    said = []
    out = {d.name: (keep, why) for d, n, keep, why in clean(flows, maps, log=said.append)}
    assert {k for k, (keep, _) in out.items() if keep} == {"w3", "w4"}
    assert {k for k, (keep, _) in out.items() if not keep} == {"w1", "w2", "wx"}
    assert "다음 판이 여기서 시작" in out["w3"][1] and "다른 폴더" in out["w2"][1] and "그 뒤에 s-v3" in out["wx"][1]
    assert "start_from" in out["w4"][1] and len(said) == 5
    assert all((tmp_path / w).exists() for w in out)  # listed only
    clean(flows, maps, apply=True, log=lambda s: None)
    assert sorted(p.name for p in tmp_path.glob("w*")) == ["w3", "w4"]
