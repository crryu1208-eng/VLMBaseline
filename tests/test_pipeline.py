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

    def __init__(self, root, fail=()):
        self.root, self.calls, self.fail = root, [], set(fail)

    def __call__(self, step, cmd):
        self.calls.append(step.name)
        if step.name in self.fail:
            self.fail.discard(step.name)
            return 1
        out = Path(step.outputs[0])
        if step.name.startswith("align:"):
            out.parent.mkdir(parents=True, exist_ok=True)
            ok = "held" not in step.name
            out.write_text(json.dumps({"decision": "accept" if ok else "hold", "chosen": 0 if ok else None,
                                       "reason": None if ok else "ambiguous: two placements fit about equally"}))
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
    fake = Fake(tmp)
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert all(r["state"] == "done" for r in st["steps"].values()), st["steps"]
    work = Path(cfg["work"])
    j = json.loads((work / "judge.json").read_text())
    assert [Path(s).name for s in j["usable"]] == ["acc", "held"] and not j["sessions"]["bad"]["usable"]
    assert "영상 내용이 비어 있음" in " ".join(j["sessions"]["bad"]["why"])
    assert fake.calls == ["align:acc", "align:held", "merge", "export", "regress:0"]
    acc = json.loads((work / "accepted.json").read_text())
    assert acc["accepted"] == ["acc"] and "ambiguous" in acc["held"]["held"]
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


def test_a_failed_step_is_taken_up_where_it_stopped(setup):
    cfg, tmp = setup
    fake = Fake(tmp, fail={"export"})
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert st["steps"]["export"]["state"] == "failed" and "package" not in st["steps"]
    assert fake.calls == ["align:acc", "align:held", "merge", "export"]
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
    # (every step after one that runs runs again: the merge needs all of them)
    assert fake.calls == ["align:acc", "align:held", "align:acc2", "merge", "export", "regress:0"]
    assert json.loads((Path(cfg["work"]) / "accepted.json").read_text())["accepted"] == ["acc", "acc2"]


def test_nothing_aligned_makes_no_candidate(setup):
    cfg, tmp = setup
    cfg = dict(cfg, sessions=[s for s in cfg["sessions"] if "held" in s or "bad" in s])
    fake = Fake(tmp)
    st = Pipeline(cfg, fake).run(log=lambda s: None)
    assert st["steps"]["choose"]["state"] == "failed" and "정합된 세션이 없습니다" in st["steps"]["choose"]["error"]
    assert fake.calls == ["align:held"] and not (Path(cfg["maps"]) / "lab_03-v2").exists()
