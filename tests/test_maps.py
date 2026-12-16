"""Stage 4 of docs/design_multiuser_server.md on one laptop: map packages with hashes, publish and roll back on the
server, fetch / switch / last good version on a device. Pass criteria (8, stage 4): a package mixing one version's
database with another's alignment does not open; poses of the old version are ignored after a switch; a device short
of disk space goes on with its last good version; a block added while a version was published survives a roll back."""
import json
import shutil
import sqlite3
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.test_device import Clock, Net, said, search
from tests.test_multiuser import LAB, demo, idx, kf  # noqa: F401  (idx is a fixture)
from tests.test_team_http import call, join
from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team
from vlmbaseline.device.device import MAP_LATER, MAP_NO_SPACE, MAP_SWITCHED, Device
from vlmbaseline.device.maps import MapCache
from vlmbaseline.maps.gate import check
from vlmbaseline.maps.package import build, manifest, sha256, verify
from vlmbaseline.spatial.tools import SpatialIndex

ALIGN = Path("outputs/live/lab_03_align.json")
AUG = Path("outputs/augmented/lab_03")


def fake_db(path, ids, extra=""):
    """A stand-in for an RTAB-Map database: its Node table (what a package checks), small."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE Node (id INTEGER PRIMARY KEY, note TEXT)")
    db.executemany("INSERT INTO Node VALUES (?, ?)", [(i, extra) for i in ids])
    db.commit()
    db.close()


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    """Two versions of lab_03 (the same scene graph, different databases) in a server's map folder."""
    if not ALIGN.exists() or not (AUG / "areas_vlm.json").exists() or not Path("data/lab_03").exists():
        pytest.skip("no lab_03 alignment / export")
    root = tmp_path_factory.mktemp("maps")
    ids = [n["id"] for n in json.loads(ALIGN.read_text())["nodes"]]
    for v in ("v1", "v2"):
        fake_db(root / f"{v}.db", ids, v)
        build(root / "server", f"lab_03-{v}", root / f"{v}.db", ALIGN, "data/lab_03", AUG)
        g = check(root / "server" / f"lab_03-{v}")  # stage 6: only a package past the gate is published
        (root / "server" / f"lab_03-{v}" / "gate.json").write_text(json.dumps(g))
    return root / "server"


@pytest.fixture
def srv(idx, maps, tmp_path):
    clock = Clock(2_000_000.0)
    d = demo(idx)
    d.team = Team(Store(str(tmp_path / "state.sqlite")), team_code="7777", map_versions={LAB: "test"}, now=clock)
    d.tokens, d.maps, d.enc = {}, str(maps), None
    d.shared[LAB].store = d.team.store
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{h.server_address[1]}"
    h.shutdown()
    idx.blocks.reset()
    idx.rally_at = None


def publish(base, tok, ver, **kw):
    return call(base, "/api/maps/publish", {"scene": LAB, "token": tok, "req_id": f"p-{ver}-{tok[:4]}",
                                            "map_version": ver, **kw})[1]


def mixed(maps, out):
    """v1's alignment and export with v2's database, the manifest rewritten so every file matches it."""
    shutil.copytree(maps / "lab_03-v1", out)
    shutil.copyfile(maps / "lab_03-v2" / "rtabmap.db", out / "rtabmap.db")
    man = manifest(out)
    man["files"]["rtabmap.db"] = {"size": (out / "rtabmap.db").stat().st_size, "sha256": sha256(out / "rtabmap.db")}
    man["db_sha256"] = man["files"]["rtabmap.db"]["sha256"]
    (out / "manifest.json").write_text(json.dumps(man))
    return out


class NetMaps(Net):
    def get_json(self, path, params=None):
        if self.down:
            raise ConnectionError("down")
        return self.http.get_json(path, params)

    def get_bytes(self, path, params=None):
        if self.down:
            raise ConnectionError("down")
        return self.http.get_bytes(path, params)


def dev_of(idx, base, user, tok, tmp_path, free=None):
    net = NetMaps(base)
    cache = MapCache(tmp_path / f"maps-{user}", net, free=free)
    return Device(SpatialIndex(idx.s), LAB, user, str(tmp_path / f"{user}.sqlite"), net, token=tok, version="test",
                  mono=Clock(0.0), boot_id="b1", maps=cache), net


def test_a_package_opens_only_whole_and_paired(maps, tmp_path):
    assert verify(maps / "lab_03-v1") == [] and verify(maps / "lab_03-v2") == []
    al = json.loads((maps / "lab_03-v1" / "align.json").read_text())
    assert al["map_version"] == "lab_03-v1" and al["match"]["in_db"] == al["match"]["aligned_nodes"]
    bad = verify(mixed(maps, tmp_path / "mix"))
    assert bad == ["align.json was not made for this rtabmap.db"]  # every file whole, the pair wrong
    t = tmp_path / "tampered"
    shutil.copytree(maps / "lab_03-v1", t)
    with open(t / "export/camera_calib.json", "r+b") as f:
        f.seek(0)
        f.write(b" ")
    assert verify(t) == ["sha256: export/camera_calib.json"]


def test_publish_is_the_leaders_and_a_mixed_package_is_refused(srv, maps):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    assert publish(base, a, "lab_03-v1")["status"] == "rejected"
    mixed(maps, maps / "lab_03-mix")
    try:
        r = publish(base, lead, "lab_03-mix")
        assert r["status"] == "rejected" and "rtabmap.db" in r["problems"][0]
    finally:
        shutil.rmtree(maps / "lab_03-mix")
    r = publish(base, lead, "lab_03-v1")
    assert r["status"] == "ok" and r["activation_id"] == 1
    assert d.idx[LAB].map_version == "lab_03-v1" == d.shared[LAB].version == d.team.map_versions[LAB]
    code, cur = call(base, f"/api/maps/current?scene={LAB}")
    assert cur["map_version"] == "lab_03-v1" and cur["activation_id"] == 1


def test_publish_waits_for_the_missions(srv, idx, tmp_path):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    dev, net = dev_of(idx, base, "A", a, tmp_path)
    dev.tick()
    search(idx, dev, kf(idx, 0))  # an assignment is active
    r = publish(base, lead, "lab_03-v1")
    assert r["status"] == "rejected" and "배정" in r["reason"]
    assert publish(base, lead, "lab_03-v1", force=True, req_id="force")["status"] == "ok"
    dev.tick()
    assert dev.update_map() == "deferred" and MAP_LATER in said(dev)  # the device ends its mission first
    assert dev.shared.version == "test" and not dev.map_ok
    dev.ask("그만", None)
    assert dev.update_map() == "ok" and dev.shared.version == "lab_03-v1"


def test_a_device_switches_and_drops_the_old_versions_poses(srv, idx, tmp_path):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    dev, net = dev_of(idx, base, "A", a, tmp_path)
    assert publish(base, lead, "lab_03-v1")["status"] == "ok"
    assert dev.tick() and not dev.map_ok and dev.server_map == "lab_03-v1"
    assert d.team.active_maps(LAB)["A"]["map_version"] == "test"  # the server sees what the device really uses
    assert dev.update_map() == "ok" and MAP_SWITCHED in said(dev)
    assert dev.shared.version == "lab_03-v1" and dev.maps.state == {"active": "lab_03-v1", "last_good": None}
    assert dev.tick() and dev.map_ok and d.team.active_maps(LAB)["A"]["map_version"] == "lab_03-v1"
    n = len(said(dev))
    r = dev.pose({"localized": True, "pose": list(kf(idx, 3)), "map_version": "test"})  # the old localization
    assert r.get("stale_map") == "test" and dev.relocalize and len(said(dev)) == n and dev.stale_poses == 1
    dev.pose({"localized": True, "pose": list(kf(idx, 3)), "map_version": "lab_03-v1"})
    assert not dev.relocalize
    assert dev.ask("대피해", kf(idx, 3))["by"] == "rule"  # works on the new version


def test_short_of_space_the_device_goes_on_with_its_map(srv, idx, tmp_path):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    dev, net = dev_of(idx, base, "A", a, tmp_path, free=lambda p: 10_000)
    assert publish(base, lead, "lab_03-v1")["status"] == "ok"
    dev.tick()
    assert dev.update_map() == "no_space" and MAP_NO_SPACE in said(dev)
    assert dev.shared.version == "test" and not dev.maps.have("lab_03-v1")
    assert not dev.map_ok and d.team.active_maps(LAB)["A"]["map_version"] == "test"  # no team assignments on v1
    r = dev.ask("대피해", kf(idx, 0))
    assert r["by"] == "rule" and r["follow"]  # evacuation and guidance go on, on the map it has
    dev.maps.free = lambda p: 10 ** 12  # space again: the download goes on
    dev.ask("그만", None)
    assert dev.update_map() == "ok" and dev.shared.version == "lab_03-v1"


def test_a_download_cut_off_goes_on_and_a_bad_one_is_thrown_away(srv, maps, idx, tmp_path):
    d, base = srv
    lead = join(base, "L", "leader")
    assert publish(base, lead, "lab_03-v1")["status"] == "ok"
    net = NetMaps(base)
    cache = MapCache(tmp_path / "c", net)
    calls = {"n": 0}
    get = net.get_bytes

    def cut(path, params=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise ConnectionError("cut")
        return get(path, params)
    net.get_bytes = cut
    assert cache.fetch("lab_03-v1")["status"] == "offline" and not cache.have("lab_03-v1")
    assert cache.fetch("lab_03-v1")["status"] == "ok" and verify(cache.path("lab_03-v1")) == []
    mixed(maps, maps / "lab_03-mix")
    try:
        r = MapCache(tmp_path / "c2", NetMaps(base)).fetch("lab_03-mix")
        assert r["status"] == "bad" and not (tmp_path / "c2" / "lab_03-mix").exists()
    finally:
        shutil.rmtree(maps / "lab_03-mix")


def test_a_block_added_while_published_survives_a_roll_back(srv, idx, tmp_path):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    assert publish(base, lead, "lab_03-v1")["status"] == "ok"
    dev, net = dev_of(idx, base, "A", a, tmp_path)
    dev.tick()
    assert dev.update_map() == "ok"
    assert publish(base, lead, "lab_03-v2", req_id="p2")["status"] == "ok"
    # a block reported on the device still on v1, while v2 is published
    pose = kf(idx, 0)
    rec = dev.idx.report_block(pose)
    assert rec["places"]
    dev.commit()
    assert dev.tick()
    s2 = d.idx[LAB].blocks.records[rec["block_id"]]
    assert s2["status"] == "active" and set(s2["places"]) >= set(rec["places"])  # found on v2 by its segment
    other = d.idx[LAB].report_block(kf(idx, 40), reporter="L", map_version="lab_03-v2")
    gone = d.idx[LAB].report_block(kf(idx, 80), reporter="L", map_version="lab_03-v2")
    d.idx[LAB].blocks.clear(gone["block_id"], by="L")
    code, r = call(base, "/api/maps/rollback", {"scene": LAB, "token": lead, "req_id": "rb", "to": "lab_03-v1"})
    assert r["status"] == "ok" and r["activation_id"] == 3 and d.shared[LAB].version == "lab_03-v1"
    v1 = d.idx[LAB].blocks.records
    assert v1[rec["block_id"]]["status"] == "active" and v1[other["block_id"]]["status"] == "active"
    assert v1[gone["block_id"]]["status"] == "cleared"  # a cleared one does not come back
    assert set(v1[other["block_id"]]["places"]) >= set(other["places"])
    assert r["blocks"] == {rec["block_id"]: "found", other["block_id"]: "found", gone["block_id"]: "found"}
    assert dev.tick() and dev.map_ok  # the device is on v1 again: nothing to switch
    assert dev.idx.blocks.records[other["block_id"]]["status"] == "active"


def test_restart_opens_the_last_good_version_when_the_new_one_is_broken(srv, idx, tmp_path):
    d, base = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    dev, net = dev_of(idx, base, "A", a, tmp_path)
    publish(base, lead, "lab_03-v1")
    dev.tick()
    dev.update_map()
    publish(base, lead, "lab_03-v2", req_id="p2")
    dev.tick()
    assert dev.update_map() == "ok" and dev.maps.state == {"active": "lab_03-v2", "last_good": "lab_03-v1"}
    blk = dev.idx.report_block(kf(idx, 0))
    dev.commit()
    dev.store.close()
    (dev.maps.path("lab_03-v2") / "align.json").write_text("{}")  # the new version broken on the device's disk
    cache = MapCache(tmp_path / "maps-A", NetMaps(base))
    idx2, ver = cache.open()
    assert ver == "lab_03-v1" and cache.state["active"] == "lab_03-v1"
    dev2 = Device(idx2, LAB, "A", str(tmp_path / "A.sqlite"), NetMaps(base), token=a, version=ver,
                  mono=Clock(0.0), boot_id="b2", maps=cache)
    assert dev2.idx.blocks.records[blk["block_id"]]["status"] == "active"  # the block, found again on v1
    assert any("이어 가지 않습니다" in s for s in said(dev2))
