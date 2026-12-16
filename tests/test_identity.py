"""Stage 6 of docs/design_multiuser_server.md on one laptop: persistent object ids across map versions, people's
decisions carried by evidence, reconnaissance scope and blocks carried to another version, incremental augmentation,
the gate before publishing. Pass criteria (8, stage 6): two chairs merged then split again (a deletion goes only to the
side its evidence is at, an old report gets two candidates), and the 6.14 checks.

Versions of lab_03 made here, each with every object renumbered (Hydra's ids change on a rebuild) and moved a little:
  v1  as recorded
  v2  two potted plants 0.31 m apart (O460, O461 of lab_03; lab_03 has no chairs) fused into one object;
      area A grows by the places of a neighbour
  v3  the two plants apart again
"""
import json
import shutil
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from tests.test_device import Clock
from tests.test_maps import ALIGN, AUG, fake_db
from tests.test_multiuser import LAB, demo, idx, kf  # noqa: F401  (idx is a fixture)
from tests.test_team_http import call, join
from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team
from vlmbaseline.maps import augment, carry, gate, identity, reviews
from vlmbaseline.maps.package import build, open_index, refind
from vlmbaseline.scene import load_export
from vlmbaseline.scene.loader import Place, Scene
from vlmbaseline.spatial.tools import SpatialIndex

A, B = "O460", "O461"  # the two plants of lab_03
OBJ_BITS = (1 << 56) - 1


def make_export(out, offset, seed, fuse=False, grow=None):
    """lab_03's export with objects renumbered (+offset) and moved up to 3 cm; fuse: A and B one object."""
    src = Path("data/lab_03")
    for f in ("keyframes/keyframes.jsonl", "camera_calib.json"):
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / f, out / f)
    g = json.loads((src / "hydra/backend/dsg.json").read_text())
    rng = np.random.default_rng(seed)
    obj = {n["id"]: n for n in g["nodes"] if n["layer"] == 2 and n.get("partition", 0) == 0}
    sym = {i: f"O{i & OBJ_BITS}" for i in obj}
    if fuse:
        ia, ib = next(i for i in obj if sym[i] == A), next(i for i in obj if sym[i] == B)
        ba, bb = obj[ia]["attributes"]["bounding_box"], obj[ib]["attributes"]["bounding_box"]
        lo = np.minimum(np.subtract(ba["world_P_center"], np.divide(ba["dimensions"], 2)),
                        np.subtract(bb["world_P_center"], np.divide(bb["dimensions"], 2)))
        hi = np.maximum(np.add(ba["world_P_center"], np.divide(ba["dimensions"], 2)),
                        np.add(bb["world_P_center"], np.divide(bb["dimensions"], 2)))
        ba["world_P_center"], ba["dimensions"] = ((lo + hi) / 2).tolist(), (hi - lo).tolist()
        g["nodes"] = [n for n in g["nodes"] if n["id"] != ib]
        g["edges"] = [e for e in g["edges"] if ib not in (e["source"], e["target"])]
        del obj[ib]
    remap = {i: i + offset for i in obj}
    for n in g["nodes"]:
        if n["id"] in remap:
            bbx = n["attributes"]["bounding_box"]
            if not (fuse and n["id"] == ia):
                bbx["world_P_center"] = (np.asarray(bbx["world_P_center"]) + rng.uniform(-0.03, 0.03, 3)).tolist()
            n["id"] = remap[n["id"]]
    for e in g["edges"]:
        e["source"], e["target"] = remap.get(e["source"], e["source"]), remap.get(e["target"], e["target"])
    (out / "hydra/backend").mkdir(parents=True, exist_ok=True)
    (out / "hydra/backend/dsg.json").write_text(json.dumps(g))
    aug = out.parent / f"{out.name}-aug"
    aug.mkdir()
    ov = json.loads((AUG / "objects_vlm.json").read_text())
    (aug / "objects_vlm.json").write_text(json.dumps({f"O{(int(k[1:]) + offset) & OBJ_BITS}": v for k, v in ov.items()
                                                      if not (fuse and k == B)}, ensure_ascii=False))
    ar = json.loads((AUG / "areas_vlm.json").read_text())
    if grow:
        a, b, n = grow
        moved = ar[str(b)]["places"][:n]
        ar[str(a)]["places"] += moved
        ar[str(b)]["places"] = ar[str(b)]["places"][n:]
    (aug / "areas_vlm.json").write_text(json.dumps(ar, ensure_ascii=False))
    return out, aug


def sym_at(scene, xyz):
    return min(scene.objects, key=lambda o: np.linalg.norm(o.center[:3] - np.asarray(xyz))).symbol


@pytest.fixture(scope="module")
def vers(tmp_path_factory):
    if not ALIGN.exists() or not (AUG / "areas_vlm.json").exists() or not Path("data/lab_03").exists():
        pytest.skip("no lab_03 alignment / export")
    root = tmp_path_factory.mktemp("v")
    ids = [n["id"] for n in json.loads(ALIGN.read_text())["nodes"]]
    fake_db(root / "db", ids)
    s0 = load_export("data/lab_03")
    # the area to grow: one with a neighbour; it takes 8 of the neighbour's places in v2
    ar = json.loads((AUG / "areas_vlm.json").read_text())
    grow_a = next(int(k) for k, r in ar.items() if r.get("neighbours") and len(r["places"]) > 10)
    grow_b = next(int(n) for n in ar[str(grow_a)]["neighbours"] if len(ar[str(n)]["places"]) > 12)
    out = {"root": root / "maps", "s0": s0, "grow": (grow_a, grow_b)}
    prev = None
    for v, off, fuse, grow in (("v1", 1000, False, None), ("v2", 2000, True, (grow_a, grow_b, 8)),
                               ("v3", 3000, False, (grow_a, grow_b, 8))):
        ex, aug = make_export(root / f"ex-{v}", off, int(off), fuse, grow)
        s = load_export(ex)
        ident = identity.first(s, f"lab_03-{v}") if prev is None else identity.resolve(
            load_export(prev / "export"), json.loads((prev / "identity.json").read_text()), s, f"lab_03-{v}")
        (root / f"id-{v}.json").write_text(json.dumps(ident))
        build(out["root"], f"lab_03-{v}", root / "db", ALIGN, ex, aug, base=prev and prev.name,
              identity=root / f"id-{v}.json")
        prev = out["root"] / f"lab_03-{v}"
        g = gate.check(prev, None if v == "v1" else out["root"] / f"lab_03-{'v1' if v == 'v2' else 'v2'}")
        (prev / "gate.json").write_text(json.dumps(g))
        out[v] = {"ident": ident, "scene": s, "pkg": prev, "gate": g}
    return out


def test_merged_then_split_keeps_the_ids(vers):
    s0, v1, v2, v3 = vers["s0"], vers["v1"], vers["v2"], vers["v3"]
    a0, b0 = s0.object(A).center, s0.object(B).center
    pa, pb = v1["ident"]["objects"][sym_at(v1["scene"], a0)], v1["ident"]["objects"][sym_at(v1["scene"], b0)]
    # v2: one object for both; one id survives, the other is its alias; every other object kept its id
    c2 = v2["ident"]["counts"]
    assert c2 == {"keep": len(s0.objects) - 2, "merge": 1}
    m2 = sym_at(v2["scene"], (a0 + b0) / 2)
    keep = v2["ident"]["objects"][m2]
    assert {keep} | {p for p, st in v2["ident"]["status"].items() if st == f"alias:{keep}"} == {pa, pb}
    assert set(v2["ident"]["members"][keep]) == {pa, pb}
    # v3: apart again, each with its own id back
    assert v3["ident"]["counts"] == {"keep": len(s0.objects) - 2, "split": 1}
    assert v3["ident"]["objects"][sym_at(v3["scene"], a0)] == pa
    assert v3["ident"]["objects"][sym_at(v3["scene"], b0)] == pb
    ids = identity.Identities().add(v1["ident"]).add(v2["ident"]).add(v3["ident"])
    # a reference made on v2 to the fused object: two candidates on v3; made on v1 to A: A alone
    assert ids.resolve("lab_03-v2", m2, "lab_03-v3") == sorted([sym_at(v3["scene"], a0), sym_at(v3["scene"], b0)])
    assert ids.resolve("lab_03-v1", sym_at(v1["scene"], a0), "lab_03-v3") == [sym_at(v3["scene"], a0)]
    assert ids.resolve("lab_03-v1", sym_at(v1["scene"], b0), "lab_03-v2") == [m2]


def test_decisions_follow_their_evidence(vers):
    """A deletion made on the fused object, its evidence at B: on v3 it goes to B only; a name without evidence
    waits for a person; nothing is put on both parts."""
    s0, v2, v3 = vers["s0"], vers["v2"], vers["v3"]
    a0, b0 = s0.object(A).center, s0.object(B).center
    m2 = sym_at(v2["scene"], (a0 + b0) / 2)
    ids = identity.Identities().add(vers["v1"]["ident"]).add(v2["ident"]).add(v3["ident"])
    pid = v2["ident"]["objects"][m2]
    ds = [{"decision_id": 1, "subject_id": pid, "symbol": m2, "map_version": "lab_03-v2", "scope": "delete",
           "value": None, "evidence_xy": [float(b0[0]), float(b0[1])]},
          {"decision_id": 2, "subject_id": pid, "symbol": m2, "map_version": "lab_03-v2", "scope": "name",
           "value": "입구 화분", "evidence_xy": None}]
    r = reviews.carry(ids, ds, "lab_03-v3", v3["scene"])
    sa, sb = sym_at(v3["scene"], a0), sym_at(v3["scene"], b0)
    assert list(r["applied"]) == [sb] and r["applied"][sb][0]["scope"] == "delete"
    assert len(r["pending"]) == 1 and r["pending"][0]["scope"] == "name"
    assert sorted(r["pending"][0]["candidates"]) == sorted([sa, sb])
    # in a package: the deleted part is gone from the map, the other stays
    idx3 = open_index(v3["pkg"])
    rf = v3["pkg"].parent / "reviews-v3.json"
    rf.write_text(json.dumps(r))
    assert reviews.apply_file(idx3, rf) == 1
    assert sb not in idx3.obj and sa in idx3.obj and idx3.pending_reviews[0]["scope"] == "name"


def test_augmentation_only_for_what_changed(vers):
    s0, v1, v2 = vers["s0"], vers["v1"], vers["v2"]
    aug1 = json.loads((v1["pkg"] / "augmented/objects_vlm.json").read_text())
    p = augment.plan(v1["scene"], v1["ident"], aug1, v2["scene"], v2["ident"], "lab_03-v1")
    m2 = sym_at(v2["scene"], (s0.object(A).center + s0.object(B).center) / 2)
    described = sum(1 for o in v1["scene"].objects if aug1.get(o.symbol, {}).get("ok"))
    assert m2 in {j["symbol"] for j in p["jobs"]} and m2 not in p["kept"]  # the fused one is described again
    assert len(p["kept"]) == described - 2  # the two plants' descriptions do not follow into the fused object
    k = next(iter(p["kept"]))
    assert p["kept"][k]["carried_from"] != k and p["kept"][k]["object_id"] == v2["ident"]["objects"][k]
    # results: one of another job (another prompt) is not taken; a new name for an old object waits for a person
    j = next(x for x in p["jobs"] if x["symbol"] == m2)
    old_sym = next(s for s in p["kept"] if p["kept"][s].get("이름"))
    jobs = p["jobs"] + [dict(j, symbol=old_sym, why="changed", old_symbol=p["kept"][old_sym]["carried_from"])]
    res = {m2: {"이름": "화분", "ok": True, "job_id": "other"},
           old_sym: {"이름": "새 이름", "ok": True, "job_id": j["job_id"]}}
    out, review = augment.merge({}, res, jobs, aug1)
    assert m2 not in out
    assert out[old_sym]["이름"] == aug1[p["kept"][old_sym]["carried_from"]]["이름"]  # the name users know stays
    assert review[0]["new_name"] == "새 이름" and out[old_sym]["이름_제안"] == "새 이름"


def test_reconnaissance_scope_does_not_cover_an_area_grown_since(vers):
    """Area a reconnoitred on v1 (its places then); on v2 it took places of its neighbour: not done, the new part
    still to do. The neighbour, reconnoitred too, is still done (its remaining places were all covered)."""
    a, b = vers["grow"]
    idx1, idx2 = open_index(vers["v1"]["pkg"]), open_index(vers["v2"]["pkg"])
    done = {x: {"result": "ok", "by": "B", "t": 1.0, "scope": carry.scope(idx1, x)} for x in (a,)}
    out, partial = carry.carry_areas(done, idx2)
    assert a not in out and partial[a]["covered"] < partial[a]["places"]
    assert partial[a]["places"] - partial[a]["covered"] >= 6
    done[b] = {"result": "ok", "by": "C", "t": 2.0, "scope": carry.scope(idx1, b)}
    out, partial = carry.carry_areas(done, idx2)
    assert a in out and out[a]["by"] in ("B", "C") and b in out  # both reconnoitred: the grown area is covered too


def corridors(seed=0, dy=1.2, jitter=0.0, base_id=0):
    """Two parallel corridors dy apart (a wall between), joined only at the far end: a U of places 0.8 m apart."""
    rng = np.random.default_rng(seed)
    places, edges, k = [], [], base_id
    xs = np.arange(0, 10.01, 0.8)
    rows = {}
    for r, y in ((0, 0.0), (1, dy)):
        for i, x in enumerate(xs):
            k += 1
            c = np.array([x, y, 0.0]) + np.r_[rng.uniform(-jitter, jitter, 2), 0]
            sq = np.array([[-.4, -.3, 0], [.4, -.3, 0], [.4, .3, 0], [-.4, .3, 0]]) + c
            places.append(Place(k, c, sq))
            rows[(r, i)] = k
            if i:
                edges.append((rows[(r, i - 1)], k))
    edges.append((rows[(0, len(xs) - 1)], rows[(1, len(xs) - 1)]))
    s = Scene(Path("."), [], places, [], [], {}, edges)
    return SpatialIndex(s), rows


def test_block_found_again_along_the_walk_not_through_the_wall():
    old, rows = corridors()
    new, rows2 = corridors(seed=1, jitter=0.1, base_id=500)  # another version: renumbered, moved
    rec = old.blocks.add([rows[(0, i)] for i in (4, 5, 6)], segment=[old.place[rows[(0, 4)]].center[:2],
                                                                    old.place[rows[(0, 6)]].center[:2]],
                         xy=old.place[rows[(0, 5)]].center[:2], map_version="v1")
    upper = {rows2[(1, i)] for i in range(13)}
    lower = {rows2[(0, i)] for i in range(13)}
    straight = set(refind(rec, new))
    assert straight & upper  # stage 4's straight-line search also closed the corridor behind the wall
    walk = set(carry.refind_walk(rec, new))
    assert walk and walk <= lower and {rows2[(0, i)] for i in (4, 5, 6)} <= walk
    # a stretch whose ends are only joined the long way round (other corridor, 20 m): not this stretch, not placed
    far = {"segment": [old.place[rows[(0, 5)]].center[:2].tolist(), old.place[rows[(1, 5)]].center[:2].tolist()]}
    assert carry.refind_walk(far, new) == []


def test_gate_finds_a_walk_through_a_wall(vers, tmp_path):
    v1 = vers["v1"]
    assert v1["gate"]["ok"], v1["gate"]["failed"]
    assert {c["check"]: c["ok"] for c in vers["v2"]["gate"]["checks"]}["wall_edges"]
    idx1 = open_index(v1["pkg"])
    grid = gate.floor_grid(idx1.s)
    rng = np.random.default_rng(3)
    ids = list(idx1.adj)
    a = b = None
    for _ in range(5000):
        x, y = rng.choice(ids, 2)
        A_, B_ = idx1.place[x].center[:2], idx1.place[y].center[:2]
        if 1.5 < np.linalg.norm(A_ - B_) < 4 and gate.off_floor(grid, A_, B_) > 1.0:
            a, b = int(x), int(y)
            break
    assert a is not None
    ex = tmp_path / "ex"
    shutil.copytree(v1["pkg"] / "export", ex)
    g = json.loads((ex / "hydra/backend/dsg.json").read_text())
    g["edges"].append({"source": a, "target": b, "info": {}})
    (ex / "hydra/backend/dsg.json").write_text(json.dumps(g))
    build(tmp_path / "maps", "bad", Path(vers["root"]).parent / "db", ALIGN, ex, v1["pkg"] / "augmented")
    r = gate.check(tmp_path / "maps" / "bad", v1["pkg"])
    w = next(c for c in r["checks"] if c["check"] == "wall_edges")
    assert not r["ok"] and not w["ok"] and w["new_edges"] == 1 and w["through_walls"][0]["edge"] in ([a, b], [b, a])
    assert {c["check"] for c in r["checks"]} >= {"package", "wall_edges", "exits", "islands", "duplicates",
                                                 "identity", "area_names", "localization", "query_bench"}
    al = gate.check(v1["pkg"], None, alignment=[{"session": "s2", "decision": "hold", "reason": "ambiguous"}])
    assert not al["ok"] and "alignment" in al["failed"]
    assert next(c for c in al["checks"] if c["check"] == "alignment")["level"] == "block"


# ------------------------------------------------------------ the server: publish v1 -> v2 -> v3
@pytest.fixture
def srv(idx, vers, tmp_path):
    clock = Clock(3_000_000.0)
    d = demo(idx)
    d.team = Team(Store(str(tmp_path / "state.sqlite")), team_code="7777", map_versions={LAB: "test"}, now=clock)
    d.team.translate = d._translate
    d.tokens, d.maps, d.enc = {}, str(vers["root"]), None
    d.shared[LAB].store = d.team.store
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{h.server_address[1]}"
    h.shutdown()
    idx.blocks.reset()
    idx.rally_at = None


def publish(base, tok, ver, **kw):
    return call(base, "/api/maps/publish", {"scene": LAB, "token": tok, "req_id": f"p-{ver}", "map_version": ver,
                                            **kw})[1]


def report(base, tok, ev, target, ver, result="found"):
    return call(base, "/api/report", {"scene": LAB, "token": tok, "req_id": ev, "event_id": ev, "target_id": target,
                                      "result": result, "map_version": ver})[1]


def test_server_carries_results_and_decisions_and_old_reports(srv, vers):
    d, base = srv
    s0 = vers["s0"]
    a0, b0 = s0.object(A).center, s0.object(B).center
    lead, m = join(base, "L", "leader"), join(base, "M", "member")
    assert publish(base, lead, "lab_03-v1")["status"] == "ok"
    s1, s2, s3 = (vers[v]["scene"] for v in ("v1", "v2", "v3"))
    a1, b1 = sym_at(s1, a0), sym_at(s1, b0)
    other1 = next(o.symbol for o in s1.objects if o.label == "fire extinguisher")
    sh = d.shared[LAB]
    sh.checked = {a1: {"result": "found", "by": "M", "t": 1.0}, other1: {"result": "not_found", "by": "M", "t": 1.0}}
    r = publish(base, lead, "lab_03-v2")
    assert r["status"] == "ok" and r["checked"]["carried"] == 2
    m2 = sym_at(s2, (a0 + b0) / 2)
    o2 = sym_at(s2, s1.object(other1).center)
    assert set(sh.checked) == {m2, o2} and sh.checked[o2]["carried_from"] == other1
    # the leader deletes the fused object on v2: its evidence is at B; a report about it is made on v2
    code, rv = call(base, "/api/reviews", {"scene": LAB, "token": lead, "symbol": m2, "scope": "delete",
                                           "evidence_xy": [float(b0[0]), float(b0[1])]})
    assert rv["status"] == "ok" and rv["subject_id"] == vers["v2"]["ident"]["objects"][m2]
    assert m2 not in d.idx[LAB].obj
    assert call(base, "/api/reviews", {"scene": LAB, "token": m, "symbol": o2, "scope": "delete"})[1]["status"] \
        == "rejected"  # a member does not decide
    # v3: apart again
    r = publish(base, lead, "lab_03-v3")
    a3, b3 = sym_at(s3, a0), sym_at(s3, b0)
    assert r["status"] == "ok" and r["reviews"] == {"applied": 1, "pending": 0}
    assert b3 not in d.idx[LAB].obj and a3 in d.idx[LAB].obj  # deleted only where the evidence is
    assert r["checked"]["held"] == {m2: sorted([a3, b3])} and m2 not in sh.checked  # split: not carried
    # a late report made on v2 about the fused object: two candidates, no fact moves
    rr = report(base, m, "late-1", m2, "lab_03-v2")
    assert rr["applied"] is False and rr["why"] == "ambiguous_target" and sorted(rr["candidates"]) == sorted([a3, b3])
    assert not [f for f in d.team.facts(LAB) if f["target_id"] in (a3, b3)]
    # one made on v1 about A: A now
    rr = report(base, m, "late-2", a1, "lab_03-v1")
    assert rr["fact"]["target_id"] == a3 and rr["ref"] == a1
    code, res = call(base, f"/api/objects/resolve?scene={LAB}&ref={m2}&map_version=lab_03-v2", None)
    assert res["state"] == "one" and [o["symbol"] for o in res["objects"]] == [a3] and res["deleted"] == [b3]


def test_publish_needs_the_gate(srv, vers):
    d, base = srv
    lead = join(base, "L", "leader")
    g = vers["v1"]["pkg"] / "gate.json"
    saved = g.read_text()
    try:
        g.unlink()
        r = publish(base, lead, "lab_03-v1")
        assert r["status"] == "rejected" and "검증 관문" in r["reason"]
        bad = json.loads(saved)
        bad["manifest_sha256"] = "0" * 64  # a gate of another package
        g.write_text(json.dumps(bad))
        assert publish(base, lead, "lab_03-v1", req_id="p2")["status"] == "rejected"
        r = publish(base, lead, "lab_03-v1", req_id="p3", force_reason="현장 확인함: 지휘자 책임으로 발행")
        assert r["status"] == "ok" and r["forced"]["reason"].startswith("현장 확인함")
    finally:
        g.write_text(saved)
