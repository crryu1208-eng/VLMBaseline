"""Stage 8: the candidate's objects (maps/objects.py). The base version's checked objects are carried; what a new
session saw is checked against them and against what the base check removed; only the rest waits for a person."""
import base64
import json
from pathlib import Path

import numpy as np

from tests.test_identity import make_export
from vlmbaseline.maps.objects import build
from vlmbaseline.scene import load_export
from vlmbaseline.scene.loader import OBJECTS


def _node(nid, label, center, size, feat=None):
    return {"id": nid, "layer": 2, "partition": 0, "attributes": {
        "name": label, "bounding_box": {"world_P_center": [float(v) for v in center], "dimensions": [float(v) for v in size]},
        "semantic_feature": {"data": [float(v) for v in feat]} if feat is not None else {},
        "metadata": {"ov": {"id": nid & 0xFFFF, "source": "ov", "n_obs": 5}}}}


def test_checked_objects_carried_new_ones_left_to_a_person(tmp_path):
    base = tmp_path / "base"
    make_export(base, 0, 1)
    cand = tmp_path / "cand"
    make_export(cand, 5000, 2)  # the merged map: its own (unchecked) objects, renumbered
    b = load_export(base)
    door = next(o for o in b.objects if o.label == "door")
    # what the base check removed: a 'wall' piece at a free spot
    junk_c = np.array([door.center[0] + 0.0, door.center[1] + 0.0, 2.6])
    emb = np.zeros(768, np.float16)
    emb[0] = 1
    (base / "hydra/backend/ov_objects.json").write_text(json.dumps([
        {"id": 77, "removed": True, "check": "J", "label": "ceiling", "center": junk_c.tolist(), "size": [0.5, 0.5, 0.1],
         "emb": base64.b64encode(emb.tobytes()).decode()}]))
    # the new session's fusion: the door again, the junk again, a chair nowhere in the base, a plant to keep
    f = np.zeros(768, np.float32)
    f[0] = 1
    o_id = ord("O") << 56
    fused = json.loads((cand / "hydra/backend/dsg.json").read_text())
    fused["nodes"] = [n for n in fused["nodes"] if (n["layer"], n.get("partition", 0)) != OBJECTS]
    fused["edges"] = []
    far = np.array([door.center[0] + 0.1, door.center[1] + 0.1, door.center[2]])
    new1 = np.array([30.0, -26.0, 0.5])  # far from every base object (lab_03's east end)
    new2 = np.array([30.0, -28.0, 0.5])
    fused["nodes"] += [_node(o_id | 9001, "door", far, door.size), _node(o_id | 9002, "ceiling", junk_c + 0.05,
                       [0.5, 0.5, 0.1], f), _node(o_id | 9003, "chair", new1, [0.5, 0.5, 0.9]),
                       _node(o_id | 9004, "plant", new2, [0.4, 0.4, 0.8])]
    fd = tmp_path / "fused.json"
    fd.write_text(json.dumps(fused))
    dec = tmp_path / "checks.json"
    dec.write_text(json.dumps({"O9004": {"label": "potted plant"}}))
    r = build(cand, base, fd, tmp_path / "out", decisions=dec)
    by = {o["symbol"]: o for o in r["objects"]}
    assert by["O9001"]["result"] == "seen" and by["O9001"]["base"] == door.symbol
    assert by["O9002"]["result"] == "removed" and "물체 아님" in by["O9002"]["why"]
    assert by["O9003"]["result"] == "pending" and "decision" not in by["O9003"]
    assert by["O9004"]["result"] == "pending" and by["O9004"]["decision"] == {"label": "potted plant"}
    s = load_export(tmp_path / "out")
    syms = {o.symbol: o for o in s.objects}
    # every base object as it was (its symbol: its persistent id carries), the kept plant relabelled, the chair out
    assert {o.symbol for o in b.objects} <= set(syms) and len(s.objects) == len(b.objects) + 1
    assert syms["O9004"].label == "potted plant" and "O9003" not in syms
    assert all(o.place in {p.id for p in s.places} for o in s.objects)  # each under a floor place of the candidate
    assert r["counts"] == {"seen": 1, "removed": 1, "pending": 2, "decided": 1, "kept_new": 1, "base": len(b.objects),
                           "base_seen_again": 1, "objects": len(b.objects) + 1}
    rec = json.loads((tmp_path / "out/removed_objects.json").read_text())  # travels with the candidate's package
    assert [r["symbol"] for r in rec] == ["fusion 77"] and rec[0]["emb"]
