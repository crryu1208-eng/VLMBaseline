"""What the users on one map share while they walk (one per scene, kept by the demo server).

Every change is an event with a sequence number, in one order for everyone: a page asks for the events after the last
number it has (GET /api/shared?scene=&after=) and gets them in the same order as every other page; the server is the
only writer, under its lock. Kinds:

  user      a user's position (area) changed, or the user came / went quiet (positions are also in 'users')
  block     a passage reported blocked ('막혔어'): xy, places closed; every evacuation / rally takes it
  checked   a search target confirmed: symbol, result (found / not_found)
  area      an area reconnoitred: area, result (ok / note), the notes said there
  note      a note on an area ('특이사항 ...')
  rally     the rally point set (name)
  mission   a user's mission started / ended (kind, name, state)

Missions use it through skip_obj / skip_area / notes_of / blocks (spatial/mission.py): what the others checked is
left out, what another user is heading to now goes last, blocks and notes from anyone are taken.
Map version: the export the scene was loaded from (folder and dsg.json time); a page that sees another version
reloads the map.
With a store (demo/store.py, the server's SQLite file) the events are written there, numbered by the database, in one
order with the team's own events (assignments, observations, the confirmed rally point: demo/team.py); the state
below stays in memory as before.
"""
from __future__ import annotations

import time

KEEP = 2000  # events kept (a page further behind gets the whole state again: 'reset')


class Shared:
    def __init__(self, scene, version="", store=None):
        self.scene, self.version, self.store = scene, version, store
        self.seq, self.events = 0, []
        self.users = {}  # user -> {'pose', 't', 'state', 'area', 'mission'}
        self.blocks = []  # {'xy', 'places', 'by', 't'}
        self.checked = {}  # symbol -> {'result', 'by', 't'}
        self.areas_done = {}  # area id -> {'result', 'by', 't'}
        self.notes = {}  # area id -> [{'text', 'by', 't'}]
        self.targets = {}  # user -> ('obj', symbol) | ('area', area id): where the user's mission is heading now
        self.rally = None  # {'name', 'by', 't'}

    # ------------------------------------------------------------ events
    def add(self, kind, by, **data):
        if self.store is not None:
            with self.store.tx() as db:
                e = self.store.add_event(db, kind, by, self.scene, self.version, **data)
            self.seq = e["seq"]
        else:
            self.seq += 1
            e = {"seq": self.seq, "t": round(time.time(), 2), "kind": kind, "by": by, **data}
        self.events.append(e)
        del self.events[:-KEEP]
        return e

    def since(self, after=0):
        """The events after `after`, the users' positions and the whole shared state (small: a few hundred items)."""
        if self.store is not None:  # the team's events of this scene too, in the database's order
            evs = self.store.events(self.scene, after, KEEP + 1)
            self.seq = max(self.seq, self.store.last_seq())
            first = after + 1 if len(evs) <= KEEP else self.seq + 1
            evs = evs[:KEEP]
        else:
            evs = [e for e in self.events if e["seq"] > after]
            first = self.events[0]["seq"] if self.events else self.seq + 1
        now = time.time()
        return {"scene": self.scene, "version": self.version, "seq": self.seq,
                "reset": after < first - 1,  # some events were dropped: rely on the state below
                "events": evs,
                "users": {u: dict(v, age_s=round(now - v["t"], 1)) for u, v in self.users.items()},
                "blocks": self.blocks, "checked": self.checked, "areas_done": self.areas_done, "notes": self.notes,
                "targets": {u: list(t) for u, t in self.targets.items()}, "rally": self.rally}

    def apply(self, kind, by, data):
        """An event a device's executor made in its own copy (stage 3, /api/sync), made here too: the state it changes
        (a checked target, a reconnoitred area, a note) and the event. Blocks and positions come their own way."""
        t = round(time.time(), 2)
        if kind == "checked":
            self.checked[data["symbol"]] = {"result": data["result"], "by": by, "t": t}
        elif kind == "area":
            self.areas_done[data["area"]] = {"result": data["result"], "by": by, "t": t,
                                             **({"scope": data["scope"]} if data.get("scope") else {})}
        elif kind == "note":
            self.notes.setdefault(data["area"], []).append({"text": data["text"], "by": by, "t": t})
        elif kind not in ("mission",):
            raise ValueError(f"not a device event: {kind}")
        return self.add(kind, by, **data)

    # ------------------------------------------------------------ what the missions ask
    def skip_obj(self, me):
        def skip(sym):
            c = self.checked.get(sym)
            if c and c["by"] != me:
                return {"why": "checked", "by": c["by"]}
            for u, t in self.targets.items():
                if u != me and t == ("obj", sym):
                    return {"why": "taken", "by": u}
            return None
        return skip

    def skip_area(self, me):
        def skip(aid):
            c = self.areas_done.get(aid)
            if c and c["by"] != me:
                return {"why": "checked", "by": c["by"]}
            for u, t in self.targets.items():
                if u != me and t == ("area", aid):
                    return {"why": "taken", "by": u}
            return None
        return skip

    def notes_of(self, me):
        return lambda aid: [f"{n['by']}: {n['text']}" for n in self.notes.get(aid, []) if n["by"] != me]
