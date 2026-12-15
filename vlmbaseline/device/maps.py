"""The map versions a device keeps (design 4.2): the one in use (active), the last one that worked (last_good), and one
fetched and verified for the switch (prepared). A download goes to <root>/.part/<version>/ and becomes a version only
when every file matches the manifest and the alignment pairs with the database and the export
(maps/package.py verify). Short of disk space, nothing is fetched and the device goes on with the map it has; a
download cut off goes on from where it stopped.

    <root>/state.json   {"active", "last_good"}
    <root>/<version>/   packages that verified
    <root>/.part/<version>/   downloads under way
"""
from __future__ import annotations

import errno
import json
import os
import shutil
from pathlib import Path

from vlmbaseline.maps.package import open_index, verify

MARGIN = 1.1  # free space wanted beyond what is still to fetch


class MapCache:
    def __init__(self, root, transport=None, free=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.free = free or (lambda p: shutil.disk_usage(p).free)

    # ------------------------------------------------------------ state
    @property
    def state(self):
        try:
            return json.loads((self.root / "state.json").read_text())
        except (OSError, ValueError):
            return {"active": None, "last_good": None}

    def _save(self, st):
        tmp = self.root / "state.json.tmp"
        tmp.write_text(json.dumps(st))
        os.replace(tmp, self.root / "state.json")  # the pointer changes whole or not at all

    def have(self, ver):
        return (self.root / ver / "manifest.json").is_file()

    def path(self, ver):
        return self.root / ver

    def activate(self, ver):
        """ver is in use now; the one before becomes the last good one. Versions neither keeps are removed."""
        st = self.state
        if st.get("active") != ver:
            st = {"active": ver, "last_good": st.get("active") or st.get("last_good")}
            self._save(st)
        for p in self.root.iterdir():
            if p.is_dir() and p.name not in (st["active"], st["last_good"], ".part"):
                shutil.rmtree(p, ignore_errors=True)

    def open(self):
        """(index, version) of the version in use, else of the last good one (a version that does not open is not
        used); (None, None) when there is none."""
        st = self.state
        for ver in (st.get("active"), st.get("last_good")):
            if ver and self.have(ver) and not verify(self.path(ver), hashes=False):
                try:
                    idx = open_index(self.path(ver))
                except Exception:
                    continue
                if ver != st.get("active"):
                    self._save({"active": ver, "last_good": ver})
                return idx, ver
        return None, None

    # ------------------------------------------------------------ download
    def fetch(self, ver):
        """Fetch ver from the server: {'status': 'ok'} (verified, kept), 'no_space' (nothing more fetched; what came
        is kept to go on later), 'offline', or 'bad' (the files do not make a package: thrown away)."""
        if self.have(ver):
            return {"status": "ok"}
        try:
            man = self.transport.get_json(f"/api/maps/{ver}/manifest")
        except ConnectionError:
            return {"status": "offline"}
        part = self.root / ".part" / ver
        part.mkdir(parents=True, exist_ok=True)
        have = {f: (part / f).stat().st_size if (part / f).is_file() else 0 for f in man["files"]}
        need = sum(max(0, m["size"] - have[f]) for f, m in man["files"].items())
        free = self.free(self.root)
        if need * MARGIN > free:
            return {"status": "no_space", "need": need, "free": free}
        try:
            for f, m in man["files"].items():
                dst = part / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                off = have[f] if have[f] <= m["size"] else 0
                with open(dst, "r+b" if dst.exists() and off else "wb") as fh:
                    fh.seek(off)
                    fh.truncate()
                    while off < m["size"]:
                        data = self.transport.get_bytes(f"/api/maps/{ver}/file", {"path": f, "offset": off})
                        if not data:
                            break
                        fh.write(data)
                        off += len(data)
            (part / "manifest.json").write_text(json.dumps(man))
        except ConnectionError:
            return {"status": "offline"}
        except OSError as e:
            if e.errno == errno.ENOSPC:
                return {"status": "no_space", "need": need, "free": self.free(self.root)}
            raise
        bad = verify(part)
        if bad:
            shutil.rmtree(part, ignore_errors=True)
            return {"status": "bad", "problems": bad[:5]}
        os.replace(part, self.root / ver)
        return {"status": "ok"}
