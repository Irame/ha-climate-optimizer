"""Overrides: a room brought to a temperature, or a unit run for a while, and then
back to the plan.

A room override ("target") gives the room a temperature from a time on (now, or
"warm by 18:00"), with a comfort function steep enough that the plan reaches it
whatever electricity costs; the plan only chooses when to heat towards it. It
ends once reached (or a while after, or at a set time). A unit override ("run")
keeps a unit running for some minutes whatever the temperature, like a heater
switched on by a button for a quarter of an hour.

They live in the store, so a restart of the optimizer or of Home Assistant
does not lose one half way.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .comfort import zone_lookup
from .model.layout import Layout

MIN = 60_000
FAR = 10 * 365 * 864e5  # "until reached": as far as the plan reaches
REACHED_K = 0.2  # within this of the target counts as reached
GIVE_UP_H = 12.0  # a target not reached in this long is dropped
REACH_RATE_K_H = 1.0  # a first guess how fast a room gets there (the next plan knows better)
REACH_MARGIN_MIN = 15.0  # the plan holds a target this much past when it should be reached
REACH_SLACK_K = 0.1  # the plan aims at the edge of the target's deadband, and may stay a hair short of it
PLATEAU_K = 0.1  # within this of the most the plan gets a room there: as far as it goes
PLATEAU_RISE_K = 0.3  # (when it gets it this much nearer at all)


@dataclass
class Override:
    id: str
    kind: str  # "target" | "run"
    created: int
    zone: str | None = None  # target
    target: float | None = None
    direction: str = "up"  # heat up to it, or cool down to it
    ready_at: int | None = None  # when it should be reached; None: as soon as it can
    hold_min: float = 0.0  # kept this long after it is reached (and ready_at has come)
    until: int | None = None  # or kept until then
    reached: int | None = None
    unit: str | None = None  # run
    end: int | None = None
    source: str = "ui"
    max_level: int | None = None  # no higher fan level meanwhile (0: the quietest), the room's units for a target

    @property
    def start(self) -> int:
        return self.ready_at or self.created

    def ends_at(self) -> int | None:
        """When it ends, as far as known yet."""
        if self.kind == "run":
            return self.end
        if self.until is not None:
            return self.until
        if self.reached is not None:
            return int(max(self.start, self.reached) + self.hold_min * MIN)
        return None

    def to_dict(self) -> dict:
        return {**asdict(self), "ends_at": self.ends_at()}


def parse_time(v, now_ms: float, tz) -> int | None:
    """A point in time from the UI or Home Assistant: ms, an ISO timestamp, or
    "HH:MM" (today, or tomorrow when that has passed). Empty: none."""
    if v is None or v == "" or v == 0:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip()
    if s.isdigit():
        return int(s)
    now = datetime.fromtimestamp(now_ms / 1000, tz)
    if len(s) <= 5 and ":" in s:
        h, m = (int(x) for x in s.split(":"))
        d = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if d.timestamp() * 1000 <= now_ms:
            d += timedelta(days=1)
        return int(d.timestamp() * 1000)
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=tz)
    return int(d.timestamp() * 1000)


def find_zone(layout: Layout, mapping: dict, name: str) -> str | None:
    """A room by id, name, German name, alias, or an entity in it (its thermometer, a unit's proxy)."""
    key = str(name or "").strip().lower()
    hit = zone_lookup({z.id: z.name for z in layout.zones}, {z.id: list(z.aliases) for z in layout.zones}).get(key)
    if hit:
        return hit
    for zid, zm in (mapping.get("zones") or {}).items():
        if key == str(zm.get("thermometer") or "").lower():
            return zid
    u = find_unit(layout, mapping, name)
    return next((x.zone for x in layout.units if x.id == u), None)


def find_unit(layout: Layout, mapping: dict, name: str) -> str | None:
    """A unit by id, name, or one of its entities (proxy, the device under it, its plug)."""
    key = str(name or "").strip().lower()
    for u in layout.units:
        m = (mapping.get("units") or {}).get(u.id) or {}
        names = {u.id, u.name, m.get("proxy"), m.get("source"), m.get("power"), m.get("switch")}
        if key in {str(x).lower() for x in names if x}:
            return u.id
    return None


def _locked(f):
    """Changed from the API (event loop) and while planning (a worker thread): one at a time."""
    def g(self, *a, **k):
        with self.lock:
            return f(self, *a, **k)
    g.__doc__ = f.__doc__
    return g


class Overrides:
    def __init__(self, store, settings=None):
        """settings: returns the optimizer's settings (mpc.Settings) for the limits below."""
        self.store = store
        self._settings = settings
        self.lock = threading.RLock()
        self.items: list[Override] = []
        for d in store.get("overrides") or []:
            try:
                self.items.append(Override(**{k: v for k, v in d.items() if k in Override.__dataclass_fields__}))
            except TypeError:
                pass

    def _st(self):
        if self._settings is not None:
            return self._settings()
        from .mpc import Settings
        return Settings()

    def save(self) -> None:
        self.store.put("overrides", [asdict(o) for o in self.items])

    def list(self) -> list[dict]:
        return [o.to_dict() for o in self.items]

    @_locked
    def add_target(self, zone: str, target: float, now_ms: float, temp_now: float | None, ready_at: int | None = None,
                   hold_min: float = 0.0, until: int | None = None, source: str = "ui", max_level: int | None = None) -> Override:
        """One per room: a new one replaces the one before."""
        if ready_at is not None and ready_at <= now_ms:
            ready_at = None
        reached_k = self._st().override_reached_k
        direction = "down" if temp_now is not None and np.isfinite(temp_now) and temp_now > target + reached_k else "up"
        o = Override(id=uuid.uuid4().hex[:8], kind="target", created=int(now_ms), zone=zone, target=float(target),
                     direction=direction, ready_at=ready_at, hold_min=float(hold_min or 0.0), until=until, source=source,
                     max_level=max_level)
        self.items = [x for x in self.items if not (x.kind == "target" and x.zone == zone)] + [o]
        self.save()
        return o

    @_locked
    def add_run(self, unit: str, minutes: float, now_ms: float, source: str = "ui", max_level: int | None = None) -> Override:
        o = Override(id=uuid.uuid4().hex[:8], kind="run", created=int(now_ms), unit=unit,
                     end=int(now_ms + minutes * MIN), source=source, max_level=max_level)
        self.items = [x for x in self.items if not (x.kind == "run" and x.unit == unit)] + [o]
        self.save()
        return o

    @_locked
    def cancel(self, id: str | None = None, zone: str | None = None, unit: str | None = None) -> list[Override]:
        gone = [o for o in self.items if (id and o.id == id) or (zone and o.kind == "target" and o.zone == zone)
                or (unit and o.kind == "run" and o.unit == unit)]
        if gone:
            self.items = [o for o in self.items if o not in gone]
            self.save()
        return gone

    def run_for(self, unit: str, now_ms: float) -> Override | None:
        # a minute's slack at the start: a proxy's clock, or the demo's, may run a little behind
        return next((o for o in self.items if o.kind == "run" and o.unit == unit and o.created - MIN <= now_ms < (o.end or 0)), None)

    @_locked
    def tick(self, now_ms: float, temps: dict[str, float]) -> list[tuple[Override, str]]:
        """Note what was reached, and drop what is over; returns those, with why."""
        done, changed = [], False
        st = self._st()
        reached_k, give_up_h = st.override_reached_k, st.override_give_up_h
        for o in list(self.items):
            if o.kind == "target":
                t = temps.get(o.zone)
                if o.reached is None and now_ms >= o.start and t is not None and np.isfinite(t):
                    if (o.direction == "up" and t >= o.target - reached_k) or (o.direction == "down" and t <= o.target + reached_k):
                        o.reached, changed = int(now_ms), True
                end = o.ends_at()
                if end is not None and now_ms >= end:
                    done.append((o, "held as long as asked" if o.until or o.hold_min else "reached"))
                elif o.reached is None and now_ms - o.start > give_up_h * 3.6e6:
                    done.append((o, f"not reached in {give_up_h:g} h"))
            elif now_ms >= (o.end or 0):
                done.append((o, "ran as long as asked"))
        if done:
            self.items = [o for o in self.items if o not in [d[0] for d in done]]
            changed = True
        if changed:
            self.save()
        return done

    def specs(self, now_ms: float, layout: Layout, tz, reach: dict | None = None) -> list[dict]:
        """The room overrides as rules for resolve(): above the calendar, and the
        room's units free of lockouts while they hold."""
        out = []
        for o in self.items:
            if o.kind != "target":
                continue
            end = self.plan_end(o, now_ms, reach)
            out.append({"action": "target", "zones": [o.zone], "target": o.target, "function": f"override-{o.direction}",
                        "units": [u.id for u in layout.units if u.zone == o.zone],
                        "start": datetime.fromtimestamp(max(o.start, now_ms - MIN) / 1000, tz),
                        "end": datetime.fromtimestamp(end / 1000, tz),
                        "name": f"Override {o.target:g} °C", "priority": 20_000, "calendar": False})
        return out

    def forced(self, unit: str, t: np.ndarray) -> np.ndarray | None:
        """Per plan step, the share of it a run keeps the unit on."""
        runs = [o for o in self.items if o.kind == "run" and o.unit == unit]
        if not runs:
            return None
        a, b = t[:-1].astype(float), t[1:].astype(float)
        f = np.zeros(len(a))
        for o in runs:
            f = np.maximum(f, np.clip((np.minimum(b, o.end) - np.maximum(a, o.created)) / (b - a), 0.0, 1.0))
        return f if f.any() else None

    def _capping(self, unit: str, zone: str | None):
        return [o for o in self.items if o.max_level is not None
                and ((o.kind == "run" and o.unit == unit) or (o.kind == "target" and zone is not None and o.zone == zone))]

    def reach_times(self, now_ms: float, temps: dict[str, float], prev=None) -> dict[str, float]:
        """When each room's target not yet reached should be (ms, by override id): where the plan
        before has the room get there, or as far as it gets it (a plan aims at the edge of the
        target's deadband, and with dear electricity or too little heat stays short of it), while
        it held the target; without a plan before, a first guess at REACH_RATE_K_H."""
        out = {}
        st = self._st()
        for o in self.items:
            if o.kind != "target" or o.ends_at() is not None:
                continue
            frm = max(o.start, now_ms)
            got = None
            if prev is not None and o.zone in prev.temp:
                held, got = self._reached_in(o, prev, frm, st.override_reached_k)
                if held and got is None:
                    got = frm + 30 * MIN  # the plan before holds it but gets no nearer: from now on, soon
            if got is None:  # no plan before that held it (the first one after it was asked for): a guess
                t_now = temps.get(o.zone)
                gap = abs(o.target - t_now) if t_now is not None and np.isfinite(t_now) else 2.0
                got = frm + float(np.clip(gap / REACH_RATE_K_H, 0.5, st.override_give_up_h)) * 3.6e6
            out[o.id] = max(got, frm)
        return out

    @staticmethod
    def _reached_in(o: Override, prev, frm: float, reached_k: float = REACHED_K) -> tuple[bool, float | None]:
        """Whether the plan before held the target, and where it has the room at it (within its
        deadband and a hair), or as near as it gets it, over the steps it held it from frm on."""
        tt = np.asarray(prev.t, float)
        end_t, temp = tt[1:], np.asarray(prev.temp[o.zone], float)[1:]  # each step's end
        win = end_t >= frm - 5 * MIN
        comf = np.asarray(prev.comfort.get(o.zone, []), float) if hasattr(prev, "comfort") else np.array([])
        if len(comf) != len(end_t):
            return False, None
        held = win & (np.abs(comf - o.target) < 0.01)
        if not held.any():
            return False, None
        idx = np.flatnonzero(held)  # the first stretch the plan held it
        stop = np.flatnonzero(np.diff(idx) > 1)
        idx = idx[: stop[0] + 1] if len(stop) else idx
        idx = idx[np.isfinite(temp[idx])]
        if not len(idx):
            return True, None
        sgn = 1.0 if o.direction == "up" else -1.0
        x = sgn * temp[idx]  # towards the target, up either way
        near = idx[x >= sgn * o.target - reached_k - REACH_SLACK_K]
        if len(near):
            return True, float(end_t[near[0]])
        if x.max() - x[0] >= PLATEAU_RISE_K:  # as far as it goes
            return True, float(end_t[idx[np.flatnonzero(x >= x.max() - PLATEAU_K)[0]]])
        return True, None

    def caps(self, unit: str, zone: str | None, t: np.ndarray, now_ms: float, reach: dict | None = None) -> np.ndarray:
        """Per plan step, the highest fan level an override allows the unit (nan: no say): a run's
        over its time, a room's target's over the time it holds, as the plan has it."""
        a, b = t[:-1].astype(float), t[1:].astype(float)
        out = np.full(len(a), np.nan)
        for o in self._capping(unit, zone):
            s0 = o.created if o.kind == "run" else max(o.start, now_ms - MIN)
            s1 = o.end if o.kind == "run" else self.plan_end(o, now_ms, reach)
            over = (b > s0) & (a < s1)
            out[over] = np.fmin(out[over], float(o.max_level))
        return out

    def cap_now(self, unit: str, zone: str | None, now_ms: float) -> int | None:
        """The highest fan level an override allows the unit now, if one says."""
        caps = [o.max_level for o in self._capping(unit, zone)
                if (o.created - MIN <= now_ms < (o.end or 0) if o.kind == "run" else o.start <= now_ms)]
        return min(caps) if caps else None

    def plan_end(self, o: Override, now_ms: float, reach: dict | None = None) -> float:
        """Until when the plan holds a room's target: when it ends, if known yet; else a little
        past when it should be reached (reach_times), and as long as it is to be held after.
        Not the whole plan: after it, the room is back to its rules (the next plan, five
        minutes on, holds it longer should it take longer)."""
        end = o.ends_at()
        if end is not None:
            return end
        if reach and o.id in reach:
            return max(reach[o.id], o.start) + (o.hold_min + self._st().override_margin_min) * MIN
        return now_ms + FAR

    def next_change(self, now_ms: float) -> float | None:
        """The next moment an override ends by the clock (a run's end, an until)."""
        ts = [e for o in self.items if (e := o.ends_at()) is not None and e > now_ms]
        return min(ts) if ts else None


def now_ms() -> float:
    return time.time() * 1000
