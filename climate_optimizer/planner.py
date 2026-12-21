"""Gathers the inputs, plans every five minutes and answers the proxies."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from . import mpc
from .comfort import OVERRIDE_FUNCTIONS, ComfortFunction, parse_event, resolve
from .config import Config
from .dispatch import FanDispatcher
from .inputs import blend_outdoor, fetch_events, fetch_forecast, fetch_prices
from .model.dataset import build_grid, parse_rows, regrid_heat
from .model.layout import Layout, Params, default_params, outdoor_max_kw
from .model.solar import irradiance
from .model.thermal import DIST, build, estimate_hidden
from .overrides import Overrides

log = logging.getLogger(__name__)
MIN = 60_000
VENT_OPEN = 0.25  # a step's share of windows open to cool from which it counts as open (later steps are shares)
OFF_STATES = ("off", "unavailable", "unknown")


def _num(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


def unit_offsets(mapping: dict) -> dict[str, list[float]]:
    """The setpoint offsets of the units under setpoint power control now."""
    return {uid: [float(x) for x in u["setpoint_offsets"]] for uid, u in (mapping.get("units") or {}).items()
            if u.get("power_control") == "setpoint" and u.get("setpoint_offsets")}


def regrid_units(params: Params, offsets: dict[str, list[float]]) -> Params:
    """A unit's heat per level learned at other setpoint offsets than it has now:
    taken along the offsets to the ones it has (and noted with them)."""
    for uid, new in offsets.items():
        u = params.units.get(uid)
        if not u or "heat" not in u:
            continue
        old = u.get("offsets")
        if old and list(old) != list(new) and len(old) == len(u["heat"]):
            u["heat"] = regrid_heat(u["heat"], old, new)
        if len(u["heat"]) == len(new):
            u["offsets"] = list(new)
    return params


RUNNING = ("heating", "cooling", "preheating", "defrosting")  # a proxy says so while the outdoor unit runs for it


def ac_running(store, mapping: dict, layout: Layout, t: np.ndarray, actions: tuple[str, ...] = RUNNING) -> np.ndarray:
    """At each time t (ms): whether some AC unit's proxy reported one of actions (its hvac_action)."""
    run = np.zeros(len(t), bool)
    if not len(t):
        return run
    for u in layout.units:
        prox = ((mapping.get("units") or {}).get(u.id) or {}).get("proxy")
        if u.kind != "ac" or not prox:
            continue
        rows = store.rows(prox, int(t[0]), int(t[-1]) + 1)
        if not rows:
            continue
        rt = np.array([float(r[0]) for r in rows])
        act = np.array([len(r) > 4 and r[4] in actions for r in rows])
        i = np.searchsorted(rt, t, side="right") - 1
        run |= (i >= 0) & act[np.clip(i, 0, None)]
    return run


def outdoor_run_min(store, mapping: dict, layout: Layout, now_ms: float, look_min: float) -> float:
    """How long the outdoor unit has run by now, by the minute: since the AC units' proxies last
    reported none of them running (one taking over from another is no stop); look_min at most."""
    t = now_ms - np.arange(int(math.ceil(look_min)), -1, -1) * MIN
    off = np.flatnonzero(~ac_running(store, mapping, layout, t))
    if not len(off):
        return float(look_min)
    return 0.0 if off[-1] == len(t) - 1 else (now_ms - t[off[-1] + 1]) / MIN


def matching_params(params: Params | None, layout: Layout, offsets: dict[str, list[float]] | None = None) -> Params:
    """The trained parameters if they describe this layout, else the defaults
    with whatever trained values still fit; heat per level along the setpoint
    offsets where a unit has other ones now."""
    base = default_params(layout)
    if params is None:
        return base
    if offsets:
        params = regrid_units(Params.from_dict(json.loads(json.dumps(params.to_dict()))), offsets)
    for z in base.zones:
        if z in params.zones:
            hw = base.zones[z].get("Hw", 0.0)
            base.zones[z].update(params.zones[z])
            if hw > 0 and base.zones[z].get("Hw", 0.0) <= 0:  # trained before the room had a window sensor
                base.zones[z]["Hw"] = hw
    for k in base.links:
        if k in params.links:
            base.links[k] = params.links[k]
    for u, d in base.units.items():
        src = params.units.get(u)
        if src and (("heat" in d and len(src.get("heat", [])) == len(d["heat"])) or ("kw" in d and "kw" in src)):
            base.units[u] = dict(src)
    base.plant.update(params.plant)
    base.plant["Qmax"] = outdoor_max_kw(layout)  # the datasheet's, as given now: not learned
    if "base" not in params.plant:  # trained before the outdoor unit had a base, an extra and a limit
        base.plant["base"] = params.plant.get("standby", 0.03)
        base.plant.pop("kq", None)
        base.plant.pop("Pmax", None)
    if "Estart" not in params.plant:  # trained before a start had an energy of its own
        base.plant["Estart"] = 0.0
    for k in ("lag_out", "lag_in"):  # trained before the warm-up after a start
        if k not in params.plant:
            base.plant[k] = 0.0
    base.building.update(params.building)
    return base


@dataclass
class ProxyRequest:
    t: float
    body: dict


@dataclass
class PlanState:
    plan: mpc.Plan | None = None
    created: float = 0.0
    error: str | None = None
    info: dict = field(default_factory=dict)


class Planner:
    def __init__(self, get_config, store, collector, ha):
        self.get_config = get_config
        self.store = store
        self.collector = collector
        self.ha = ha
        self.airing_now: tuple[int, int] | None = None  # the airing the sensor suggests
        self.overrides = Overrides(store, lambda: self.cfg.settings_obj())
        self._published: dict[str, str] = {}  # override sensors as last set in Home Assistant
        self._run_over: dict[str, float] = {}  # unit -> when its run ended (by hand or by the clock)
        self._window_task: asyncio.Task | None = None
        from collections import deque
        self._plan_took: deque = deque(maxlen=24)  # seconds the last plans took, all in (for when to start them)
        self.planning: dict | None = None  # the plan under way: since when, at what stage
        self.reach: dict = {}  # override id -> when the last plan had its room get to its target
        self.waiting = 0  # plans asked for while one is under way
        self._answered: dict[str, list] = {}  # unit -> [on, since (ms), last answered (ms)], as told the proxy
        self._wake: asyncio.Task | None = None
        self._airing_sent = False
        self.state = PlanState()
        self.dispatcher = FanDispatcher()
        self.requests: dict[str, ProxyRequest] = {}
        self._calendar: dict | None = None
        self.lock = asyncio.Lock()
        p = store.get("params")
        self.params: Params | None = Params.from_dict(p) if p else None
        self.report: dict | None = store.get("report")

    # ---- trying every level, so training sees them all ----

    def exploring(self, now_ms: float | None = None) -> dict | None:
        ex = self.store.get("explore")
        now_ms = now_ms or time.time() * 1000
        return ex if ex and ex.get("until", 0) > now_ms else None

    def explore(self, days: float, now_ms: float | None = None) -> dict | None:
        """For some days, each AC unit runs no higher than a level that takes turns
        every few hours (another one the next day at the same hour): the plan, which
        mostly reaches for the highest, then shows training what the lower ones do.
        0 days ends it."""
        now_ms = now_ms or time.time() * 1000
        ex = {"since": int(now_ms), "until": int(now_ms + days * 864e5)} if days > 0 else None
        self.store.put("explore", ex)
        return ex

    def explore_caps(self, j: int, levels: int, t: np.ndarray, tz) -> np.ndarray | None:
        """Per plan step, the highest level unit j may use while trying every level (nan: any)."""
        ex = self.exploring(float(t[0]))
        if ex is None or levels < 2:
            return None
        caps = np.full(len(t) - 1, np.nan)
        day0 = datetime.fromtimestamp(ex["since"] / 1000, tz).date()
        for k, a in enumerate(t[:-1]):
            if a >= ex["until"]:
                break
            d = datetime.fromtimestamp(a / 1000, tz)
            block = int((d.hour + d.minute / 60) // max(0.25, self.cfg.settings_obj().explore_block_h))
            caps[k] = (block + (d.date() - day0).days + j) % levels
        return caps

    # ---- the models trained, to go back to one ----

    def models(self) -> list[dict]:
        """The last trained models, newest first, with which one plans."""
        now_id = self.store.get("model_id")
        out = []
        for e in self.store.get("models") or []:
            r = e.get("report") or {}
            val = [v for v in r.get("rmse_val") or [] if v is not None and math.isfinite(v)]
            out.append({"id": e["id"], "trained": r.get("finished"), "rmse_val": round(sum(val) / len(val), 3) if val else None,
                        "days": len((r.get("days") or {}).get("train") or []) + len((r.get("days") or {}).get("val") or []),
                        "note": r.get("power_note"), "current": e["id"] == now_id,
                        "heat": {u: v.get("heat") for u, v in (e.get("params") or {}).get("units", {}).items() if v.get("heat")}})
        return out

    def remember_model(self, params: dict, checked: dict | None, report: dict) -> str:
        """A model just trained: kept with the last few, and the one planning now."""
        import uuid
        hist = self.store.get("models") or []
        if not hist and self.params is not None and self.report:  # the one before keeping them: kept too
            hist = [{"id": uuid.uuid4().hex[:8], "params": self.params.to_dict(), "checked": self.store.get("params_checked"),
                     "report": self.report}]
        e = {"id": uuid.uuid4().hex[:8], "params": params, "checked": checked, "report": report}
        self.store.put("models", ([e] + hist)[: max(1, int(self.cfg.settings_obj().models_kept))])
        self.store.put("model_id", e["id"])
        return e["id"]

    def use_model(self, mid: str) -> dict | None:
        """Plan with an earlier model again; the nightly training waits until one by hand."""
        e = next((x for x in self.store.get("models") or [] if x["id"] == mid), None)
        if e is None:
            return None
        self.params = Params.from_dict(e["params"])
        self.report = e["report"]
        self.store.put("params", e["params"])
        self.store.put("params_checked", e.get("checked") or e["params"])
        self.store.put("report", e["report"])
        self.store.put("model_id", mid)
        self.store.put("model_kept", int(time.time() * 1000))
        log.info("planning with model %s again; nightly training paused", mid)
        return e

    # ---- context ----
    @property
    def cfg(self) -> Config:
        return self.get_config()

    def tz(self) -> ZoneInfo:
        name = (self.store.get("ha_config") or {}).get("time_zone") or "UTC"
        try:
            return ZoneInfo(name)
        except Exception:
            return ZoneInfo("UTC")

    def location(self) -> dict:
        if self.cfg.location:
            return self.cfg.location
        hc = self.store.get("ha_config") or {}
        return {"lat": hc.get("latitude", 51.0), "lon": hc.get("longitude", 10.0)}

    def model(self) -> tuple[Layout, Params]:
        layout = self.cfg.layout_obj()
        return layout, matching_params(self.params, layout, unit_offsets(self.mapping()))

    def mapping(self) -> dict:
        """The configured mapping, with each AC unit's fan modes filled in when
        left empty: as its proxy reports them, else as the device lists them.
        A proxy under setpoint power control gives its levels ("+2 K"), the
        offsets, since when, and the fan modes before (for older history)."""
        m = json.loads(json.dumps(self.cfg.mapping))
        reported = self.store.get("fan_modes") or {}
        power = self.store.get("power_control") or {}
        for u in (m.get("units") or {}).values():
            pc = power.get(u.get("proxy", "")) or {}
            if pc.get("mode") == "setpoint":
                u["fan_modes_before"] = list(u.get("fan_modes") or pc.get("fan_modes_before") or [])
                u.update(power_control="setpoint", setpoint_offsets=list(pc.get("offsets") or []),
                         power_since=pc.get("since"), fan_modes=list(reported.get(u.get("proxy", "")) or []))
            if not u.get("fan_modes"):
                fm = reported.get(u.get("proxy", "")) or (self.collector.meta.get(u.get("source", "")) or {}).get("fan_modes")
                if fm:
                    u["fan_modes"] = list(fm)
        if m.get("outdoor_unit") and (of := self.store.get("outdoor_fit")):
            m["outdoor_fit"] = of  # as the last training learned it from all its days
        return m

    def frost_params(self) -> dict:
        """The frost model as last fitted on the defrosts found (model/frost.py), else its defaults."""
        from .model import frost
        return (self.store.get("frost_fit") or {}).get("params") or dict(frost.DEFAULT)

    def refit_frost(self, now_ms: float | None = None) -> dict | None:
        """Fit the frost model on the defrosts found over the days kept (two months at most); blocks
        a second or so: from a thread. None without a phase."""
        from . import defrosts
        now = now_ms or time.time() * 1000
        layout, _ = self.model()
        p = defrosts.fit(self.store, self.mapping(), self.collector.meta, layout, self.cfg.settings_obj(),
                         int(now - min(self.cfg.history_days, 60) * 864e5), int(now))
        if p is not None:
            self.store.put("frost_fit", {"params": p, "at": int(now)})
            log.info("frost model: %s defrosts, coil %.0f K below the air, %s", p["events"], p["coil_dk"],
                     "fitted" if p["fitted"] else "too few defrosts found yet: the defaults")
        return p

    def frost_forecast(self, plan, pr, inputs: dict, now: float) -> dict | None:
        """The frost on the outdoor unit now (grown and melted since a day and a half ago, cleared at each
        defrost found) and as the plan grows it on: where it reaches 1, a defrost is to be expected.
        None when not heating, without AC units or without a phase to find the defrosts in."""
        from . import defrosts
        from .model import frost
        acs = [u.id for u in pr.units if u.kind == "ac"]
        if plan.mode != "heat" or not acs or not self.cfg.mapping.get("phase"):
            return None
        p = self.frost_params()
        layout, _ = self.model()
        r = defrosts.replayed(self.store, self.mapping(), self.collector.meta, layout, self.cfg.settings_obj(), p,
                              int(now - 36 * 3.6e6), int(now))
        if r is None:
            return None
        m, F, ev = r
        f_now = float(F[-1]) if len(F) else 0.0
        e_seen = m["e_air"][np.isfinite(m["e_air"])]
        t = np.asarray(plan.t, float)
        mids = (t[:-1] + t[1:]) / 2
        tout = pr.dist[:, DIST.index("tout")]
        fc = inputs.get("forecast") or {}
        e = np.full(len(mids), np.nan)
        if len(fc.get("t", [])) and np.isfinite(fc.get("rh", [np.nan])).any():
            ok = np.isfinite(fc["rh"])
            e = np.interp(mids, fc["t"][ok], frost.vapour(fc["temp"][ok], fc["rh"][ok]))
        e = np.where(np.isfinite(e), e, e_seen[-1] if len(e_seen) else frost.vapour(tout, np.nan))
        share = np.max([plan.share[u] for u in acs], axis=0)
        dmin = float(p.get("defrost_min", 8.0))
        level, hits = frost.run_on(p, f_now, share, tout, e, np.diff(t) / MIN, dmin)
        last = max((x["end"] for x in ev), default=None)
        return {"now": round(f_now, 3), "t": [int(x) for x in t], "level": [round(f_now, 3)] + [round(float(x), 3) for x in level],
                "defrosts": [[int(t[k] + f * (t[k + 1] - t[k])), int(t[k] + f * (t[k + 1] - t[k]) + dmin * MIN)] for k, f in hits],
                "last_found": last, "fitted": bool(p.get("fitted")), "events": int(p.get("events") or 0)}

    def outdoor_now(self, now_ms: float, cloud: float | None = None) -> float:
        """The outside temperature now (model/outdoor.py): the outdoor unit's thermometer while it
        has run a while, else the other, less what the sun adds to it."""
        m = self.cfg.mapping
        bal = self.live(m.get("outdoor"))
        f = self.store.get("outdoor_fit") if m.get("outdoor_unit") else None
        if not f or not math.isfinite(bal):
            return bal
        us = self.collector.states.get(m["outdoor_unit"]) or {}
        unit = _num(us.get("state"))
        try:
            age = now_ms - datetime.fromisoformat(str(us.get("last_updated") or us.get("last_changed")).replace("Z", "+00:00")).timestamp() * 1000
        except ValueError:
            age = math.inf
        acs = [u for u in self.cfg.layout_obj().units if u.kind == "ac"]
        told = [self._answered.get(u.id) for u in acs]
        ran = any(r and r[0] and now_ms - r[1] >= 5 * MIN for r in told)  # on for five minutes at least
        ran = ran or any(((self.collector.states.get(((m.get("units") or {}).get(u.id) or {}).get("proxy", "")) or {})
                          .get("attributes") or {}).get("hvac_action") in ("heating", "cooling") for u in acs)
        if ran and age < 10 * MIN and math.isfinite(unit):
            return unit - f["offset"]
        loc = self.location()
        r = irradiance(now_ms, loc["lat"], loc["lon"], cloud)
        return bal - float(np.dot([r["D"], r["E"], r["S"], r["W"]], f["sun"]))

    def power_switch(self) -> float | None:
        """When the latest unit now under setpoint power control went over to it.
        (Back on fan speeds, the levels mean what they meant before: no switch.)"""
        ts = [float(pc["since"]) for pc in (self.store.get("power_control") or {}).values()
              if pc.get("since") and pc.get("mode") == "setpoint"]
        return max(ts) if ts else None

    def _note_power(self, eid: str, body: dict, now_ms: float) -> None:
        """How a proxy makes its device work harder: fan speeds, or setpoints past
        its reading. A change means the levels mean something else from now on."""
        mode = body.get("power_control") or "fan"
        offsets = [float(x) for x in body.get("setpoint_offsets") or []] if mode == "setpoint" else []
        fans = list(body.get("setpoint_fan_modes") or []) if mode == "setpoint" else []
        known = self.store.get("power_control") or {}
        old = known.get(eid)
        if old is None and mode == "fan":
            return  # as ever: nothing to note
        # fan modes not known before (a proxy before they were sent): taken as the same
        same_fans = old is not None and (old.get("fans") is None or old.get("fans") == fans)
        if old is not None and old.get("mode") == mode and old.get("offsets", []) == offsets and old.get("fans") == fans:
            return
        before = (old or {}).get("fan_modes_before")
        if mode == "setpoint" and not before:
            before = (self.store.get("fan_modes") or {}).get(eid) if (old or {}).get("mode", "fan") == "fan" else None
        # other offsets alone: what is learned holds along them; another control or other fan modes start anew
        same = old is not None and old.get("mode") == mode and same_fans
        since = old["since"] if same and old.get("since") else int(now_ms)
        log.info("%s: power control %s %s %s from now on", eid, mode, offsets or "", fans or "")
        self.store.put("power_control", {**known, eid: {"mode": mode, "offsets": offsets, "fans": fans, "since": since,
                                                         "fan_modes_before": before}})

    def unit_for_proxy(self, eid: str) -> str | None:
        for uid, m in (self.cfg.mapping.get("units") or {}).items():
            if m.get("proxy") == eid:
                return uid
        return None

    # ---- inputs ----
    async def fetch(self, now_ms: float) -> dict:
        cfg = self.cfg
        states = self.collector.states
        out: dict = {"errors": []}
        try:
            out["prices"] = await fetch_prices(self.ha, cfg.prices, states, now_ms, self.tz())
        except Exception as e:
            out["errors"].append(f"prices: {e}")
            out["prices"] = self.store.get("last_prices") or []
            if out["prices"] and max(x[1] for x in out["prices"]) < now_ms:
                out["errors"].append("prices: the last ones known have run out; the plan repeats the day before")
        else:
            self.store.put("last_prices", out["prices"])
            hist = {int(k): v for k, v in (self.store.get("price_history") or {}).items()}
            for s_, e_, p_ in out["prices"]:
                if s_ <= now_ms + 3.6e6:
                    hist[int(s_)] = [int(e_), p_]
            cut = now_ms - self.cfg.history_days * 864e5
            self.store.put("price_history", {str(k): v for k, v in sorted(hist.items()) if k >= cut})
        weather = cfg.mapping.get("weather")
        out["forecast"] = {"t": np.array([]), "temp": np.array([]), "cloud": np.array([]), "rh": np.array([])}
        if weather:
            try:
                out["forecast"] = await fetch_forecast(self.ha, weather)
            except Exception as e:
                out["errors"].append(f"forecast: {e}")
        cal = await self.calendar()
        out["events"] = cal["events"]
        if cal["error"]:
            out["errors"].append(f"calendar: {cal['error']}")
        return out

    async def calendar(self, refresh: bool = False) -> dict:
        """The calendar's events from yesterday to two weeks ahead, fetched at most
        every ten minutes (or now, with refresh) and shared by plan and preview."""
        cfg = self.cfg
        if not cfg.calendar:
            return {"calendar": "", "events": [], "fetched": None, "error": None}
        now = time.time() * 1000
        c = self._calendar
        if not refresh and c and c["calendar"] == cfg.calendar and now - c["fetched"] < 10 * MIN:
            return c
        tz = self.tz()
        start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
        try:
            events = await fetch_events(self.ha, cfg.calendar, start, start + timedelta(days=17), tz)
            c = {"calendar": cfg.calendar, "events": events, "fetched": now, "error": None}
        except Exception as e:
            kept = c["events"] if c and c["calendar"] == cfg.calendar else []
            c = {"calendar": cfg.calendar, "events": kept, "fetched": now, "error": str(e) or e.__class__.__name__}
        self._calendar = c
        return c

    def event_specs(self, events: list[dict]) -> tuple[list[dict], list[dict]]:
        """Calendar events as rules for resolve(), and each one with what it was taken to mean."""
        layout = self.cfg.layout_obj()
        fns = self.cfg.function_objs()
        zones = {z.id: z.name for z in layout.zones}
        units = {u.id: (u.name, u.zone) for u in layout.units}
        specs, listing = [], []
        for ev in events:
            spec = parse_event(ev["summary"], zones, units, {f.id: f.name for f in fns.values()},
                               {z.id: list(z.aliases) for z in layout.zones})
            item = {"start": int(ev["start"].timestamp() * 1000), "end": int(ev["end"].timestamp() * 1000),
                    "summary": ev["summary"], "understood": spec is not None}
            if spec:
                if spec["action"] == "target":  # the rooms' units may run then, whatever the rules say
                    spec["units"] = [u.id for u in layout.units if not spec["zones"] or u.zone in spec["zones"]]
                specs.append({**spec, "start": ev["start"], "end": ev["end"], "name": ev["summary"]})
                every = "every room" if spec["action"] != "lockout" else "every unit"
                if spec["action"] == "comfort":
                    item["effect"] = f"{fns[spec['function']].name} in " + (", ".join(zones[z] for z in spec["zones"]) or every)
                elif spec["action"] == "offset":
                    item["effect"] = f"comfort {spec['offset']:+g} K in " + (", ".join(zones[z] for z in spec["zones"]) or every)
                elif spec["action"] == "no_airing":
                    item["effect"] = "no airing suggested"
                elif spec["action"] == "max_level":
                    item["effect"] = f"fan level at most {spec['level']}: " + (", ".join(units[u][0] for u in spec["units"]) or "every unit")
                elif spec["action"] == "target":
                    item["effect"] = f"{spec['target']:g} °C in " + (", ".join(zones[z] for z in spec["zones"]) or every)
                else:
                    item["effect"] = "off: " + (", ".join(units[u][0] for u in spec["units"]) or every)
            listing.append(item)
        return specs, listing

    def hidden_state(self, layout: Layout, params: Params, now_ms: float) -> tuple[np.ndarray, np.ndarray, str]:
        """Surfaces and structure from the last days of air temperatures."""
        from .collector import tracked_entities
        cfg = self.cfg
        ents = tracked_entities(cfg.mapping)
        ex = self.store.export(ents, int(now_ms - 4 * 864e5), int(now_ms), self.collector.meta,
                               {**self.location(), "tz": str(self.tz())})
        try:
            grid = build_grid(parse_rows(ex), layout, self.mapping(), min_hours=6)
        except ValueError as e:
            return None, None, str(e)
        sysm = build(layout, params)
        Tm, Tw = estimate_hidden(sysm, grid.T, grid.tout, grid.sol, grid.dt_h)
        return Tm[-1], Tw[-1], f"from {grid.K} steps"

    def live(self, eid: str | None) -> float:
        s = self.collector.states.get(eid or "")
        return _num(s.get("state")) if s else math.nan

    def last_reading(self, eid: str | None, now_ms: float, hours: float = 12.0) -> list | None:
        """[time, value] of a sensor's last reading in the store, within hours."""
        if not eid:
            return None
        for r in reversed(self.store.rows(eid, int(now_ms - hours * 3.6e6), int(now_ms) + 1, before=False)):
            v = _num(r[1])
            if math.isfinite(v):
                return [int(r[0]), v]
        return None

    # ---- correcting the plans by their misses ----
    # how much and how fast: Settings (correction_limit_kw, correction_take_up_h, correction_half_life_h)
    CORR_LIMIT_K = 0.6  # nor more than moves the room this much in an hour

    def correction(self) -> dict:
        return (self.store.get("correction") or {}).get("zones") or {}

    def recent(self, layout: Layout, params: Params, now_ms: float) -> dict:
        """The last days on the five-minute grid, with surfaces and structure estimated
        from them: for the state now, and for what the model got wrong lately."""
        from .collector import tracked_entities
        cfg = self.cfg
        ents = tracked_entities(cfg.mapping)
        ex = self.store.export(ents, int(now_ms - 4 * 864e5), int(now_ms), self.collector.meta,
                               {**self.location(), "tz": str(self.tz())})
        try:
            grid = build_grid(parse_rows(ex), layout, self.mapping(), min_hours=6)
        except ValueError as e:
            return {"grid": None, "how": str(e)}
        Tm, Tw = estimate_hidden(build(layout, params), grid.T, grid.tout, grid.sol, grid.dt_h)
        return {"grid": grid, "Tm": Tm, "Tw": Tw, "how": f"from {grid.K} steps"}

    def hidden_state(self, layout: Layout, params: Params, now_ms: float) -> tuple[np.ndarray, np.ndarray, str]:
        """Surfaces and structure from the last days of air temperatures."""
        r = self.recent(layout, params, now_ms)
        if r.get("grid") is None:
            return None, None, r["how"]
        return r["Tm"][-1], r["Tw"][-1], r["how"]

    def update_correction(self, now_ms: float, layout: Layout, params: Params, recent: dict) -> dict:
        """The model run again over the last hour, with what the units really did, against
        what the thermometers say now (correction.hour_misses): what it keeps missing a room
        by goes into the plans as heat that room gains or loses beyond the model. Once every
        five minutes; not over an hour with a window open, nor on readings older than a while.
        Learned whether or not the plans use it (Settings), so that it is up to date once they do."""
        from .model.correction import hour_misses, hour_response, step, with_correction
        cur = self.store.get("correction") or {}
        zones = dict(cur.get("zones") or {})
        t_last = float(cur.get("t") or 0)
        if now_ms - t_last < 4.5 * MIN:
            return zones
        grid = recent.get("grid")
        misses = {}
        if grid is not None and grid.K and now_ms - (grid.t[-1] + grid.step_min * MIN) < 15 * MIN:
            kw_now = {z: float((zones.get(z) or {}).get("kw", 0.0)) for z in layout.zone_ids}
            # the model as the plans have it, the correction in: the misses are what is left over
            misses = hour_misses(layout, with_correction(params, kw_now), grid, (recent["Tm"], recent["Tw"]), grid.K - 1)
        st = self.cfg.settings_obj()
        gain = min(1.0, (5.0 / 60.0) / max(st.correction_take_up_h, 0.1))  # of the miss, each five minutes
        leak = 0.5 ** (5.0 / 60.0 / max(st.correction_half_life_h, 0.5))
        # last moved a while ago (the optimizer down, or an older version's): faded as it would have
        # been every five minutes since, and over an hour on, what it missed by starts afresh
        gap = (now_ms - t_last) / MIN if t_last else math.inf
        fade = leak ** max(0.0, (gap - 5.0) / 5.0)
        for z in layout.zone_ids:
            c = dict(zones.get(z) or {"kw": 0.0})
            c["kw"] = float(c.get("kw", 0.0)) * fade
            if gap > 60:
                c.pop("err", None)
                c.pop("miss", None)
            err = misses.get(z)
            if err is None:
                c["kw"] = float(c.get("kw", 0.0)) * leak
            else:
                r = hour_response(layout, params, z)
                lim = min(st.correction_limit_kw, self.CORR_LIMIT_K / r) if r > 1e-6 else 0.0
                kw0 = float(c.get("kw", 0.0))
                c["kw"] = step(kw0, err, r, gain, leak, lim)
                c["err"] = round(0.9 * float(c.get("err", err)) + 0.1 * err, 3)  # left over, with the correction
                # what the model alone misses an hour on (shown): the leftover, and what the correction made up
                c["miss"] = round(0.9 * float(c.get("miss", err)) + 0.1 * (err + r * kw0), 3)
            c["kw"] = round(c["kw"], 4)
            zones[z] = c
        self.store.put("correction", {"t": int(now_ms), "zones": zones})
        return zones

    def build_problem(self, now_ms: float, inputs: dict, hold: bool = False) -> tuple[mpc.Problem, dict]:
        """hold: the step under way stays as the units run now (a plan on the clock); a plan
        someone asked for may change it at once."""
        cfg = self.cfg
        layout, params = self.model()
        st = cfg.settings_obj()
        recent = self.recent(layout, params, now_ms)  # the state now, and what the model got wrong lately
        corr = {}
        try:  # learned also while the plans leave it out: up to date once they use it
            corr = self.update_correction(now_ms, layout, params, recent)
        except Exception:  # a correction that fails must not stop the plan
            log.exception("plan correction")
        if not st.plan_correction:
            corr = {}
        for z, c in corr.items():
            if z in params.zones and abs(c.get("kw", 0.0)) > 1e-4:
                params.zones[z]["q"] = params.zones[z].get("q", 0.0) + c["kw"]  # a copy: the model stays
        sysm = build(layout, params)
        tz = self.tz()
        loc = self.location()
        mapping = cfg.mapping
        zmap = mapping.get("zones") or {}
        umap = mapping.get("units") or {}
        info: dict = {"notes": list(inputs.get("errors", []))}
        info["correction"] = corr
        for z, c in corr.items():
            if abs(c.get("kw", 0.0)) >= 0.02:
                name = next((x.name for x in layout.zones if x.id == z), z)
                info["notes"].append(f"{name}: planned with {c['kw'] * 1000:+.0f} W beyond the model "
                                     f"(run over an hour with what the units really did, the model alone ends the room "
                                     f"{abs(c.get('miss', 0.0)):.1f} K too {'warm' if c.get('miss', 0.0) > 0 else 'cold'})")

        prices = inputs.get("prices") or []
        if not prices:
            raise ValueError("no prices")
        price_end = max(e for _, e, _ in prices)
        t = mpc.step_grid(int(now_ms), price_end, st)
        N = len(t) - 1
        mid = (t[:-1] + t[1:]) / 2

        # disturbances, averaged over each step
        fc = inputs["forecast"]
        tout_now = self.outdoor_now(now_ms, float(fc["cloud"][0]) if len(fc["t"]) else None)
        dist = np.zeros((N, len(DIST)))
        ghi, cloud = np.zeros(N), np.zeros(N)  # for the page: sun on the ground, cloud cover
        cloud_t = fc["t"] if len(fc["t"]) else np.array([now_ms])
        cloud_v = fc["cloud"] if len(fc["t"]) else np.array([0.6])
        for k in range(N):
            n = max(1, int(round((t[k + 1] - t[k]) / (10 * MIN))))
            ts = t[k] + (np.arange(n) + 0.5) * (t[k + 1] - t[k]) / n
            to = blend_outdoor(fc["t"], fc["temp"], now_ms, tout_now, ts)
            cl = np.interp(ts, cloud_t, cloud_v)
            irr = np.array([[(r := irradiance(x, loc["lat"], loc["lon"], c))["D"], r["E"], r["S"], r["W"], r["ghi"]]
                            for x, c in zip(ts, cl)]).mean(axis=0)
            sol = irr[:4]
            ghi[k], cloud[k] = irr[4], cl.mean()
            hrs = np.array([(lambda d: d.hour + d.minute / 60)(datetime.fromtimestamp(x / 1000, tz)) for x in ts])
            dist[k] = [to.mean(), *sol, np.cos(2 * np.pi * hrs / 24).mean(), np.sin(2 * np.pi * hrs / 24).mean(), 1.0]
        if not math.isfinite(tout_now) and not len(fc["t"]):
            info["notes"].append("no outdoor temperature: assuming 5 °C")
        price = mpc.price_steps(t, prices)

        # state now
        zids = layout.zone_ids
        Ta = np.array([self.live(zmap.get(z, {}).get("thermometer")) for z in zids])
        for i, z in enumerate(zids):  # a thermometer not reporting: its last reading, not the other rooms'
            if not math.isfinite(Ta[i]):
                last = self.last_reading(zmap.get(z, {}).get("thermometer"), now_ms)
                if last:
                    Ta[i] = last[1]
                    info["notes"].append(f"{layout.zones[i].name}: thermometer not reporting since "
                                         f"{datetime.fromtimestamp(last[0] / 1000, tz).strftime('%H:%M')}; planned from its last reading, {last[1]:.1f} °C")
        Tm, Tw, how = (recent["Tm"][-1], recent["Tw"][-1], recent["how"]) if recent.get("grid") is not None else (None, None, recent["how"])
        if Tm is None:
            info["notes"].append(f"state estimate: {how}; assuming surfaces at room temperature")
        if (ex := self.exploring(now_ms)) is not None:
            info["notes"].append("Trying every level until " + datetime.fromtimestamp(ex["until"] / 1000, tz).strftime("%d.%m. %H:%M")
                                 + f": the highest level allowed takes turns every {st.explore_block_h:g} h, so training sees them all")
        known = np.isfinite(Ta)
        if not known.any():
            raise ValueError("no room temperature available")
        Ta = np.where(known, Ta, np.nanmean(Ta))
        if Tm is None:
            Tm = Ta.copy()
            Tw = Ta - 1.5
        x0 = np.concatenate([Ta, Tm, Tw])

        # windows: open now -> open for a while, and the units there stay off
        win = np.zeros((N, sysm.nw))
        starts_min = (t[:-1] - now_ms) / MIN
        open_zone = set()
        opened = self.windows_open()
        for j, z in enumerate(layout.window_zones):
            if z in opened and now_ms - opened[z] >= st.window_open_after_min * MIN - 1000:
                win[starts_min < st.window_assume_open_min, j] = 1.0
                open_zone.add(z)
            elif z in opened:
                name = next((x.name for x in layout.zones if x.id == z), z)
                info["notes"].append(f"{name}: window just opened; it counts once open {st.window_open_after_min:g} min")

        # schedule
        step_starts = [datetime.fromtimestamp(x / 1000, tz) for x in t[:-1]]
        step_ends = [datetime.fromtimestamp(x / 1000, tz) for x in t[1:]]
        fns = self.cfg.function_objs()
        events, listing = self.event_specs([e for e in inputs.get("events", [])
                                            if e["end"] > step_starts[0] and e["start"] < step_ends[-1]])
        for item in listing:
            if not item["understood"]:
                info["notes"].append(f"calendar event not understood: {item['summary']}")
        # overrides: what was reached or is over goes; the rest beats rules and calendar
        temps = {z: self.live(zmap.get(z, {}).get("thermometer")) for z in zids}
        for o, why in self.overrides.tick(now_ms, temps):
            log.info("override over: %s %s (%s)", o.kind, o.zone or o.unit, why)
        prev = self.state.plan if self.state.plan is not None and now_ms - (self.state.created or 0) < 15 * MIN else None
        reach = self.overrides.reach_times(now_ms, temps, prev)  # a target is held until reached, not the whole plan
        self.reach = reach  # for the overview: until when the plan holds each
        res = resolve(step_starts, step_ends, zids, [u.id for u in layout.units], cfg.defaults, cfg.rule_objs(),
                      events + self.away_specs(now_ms, tz) + self.overrides.specs(now_ms, layout, tz, reach))

        # comfort temperatures: the proxy's target, else the configured one; an override's where it holds
        comfort, functions, proxies = {}, {}, {}
        none = ComfortFunction("none", "No comfort temperature")
        for z in zids:
            base = cfg.shadow_comfort.get(z, math.nan) if cfg.shadow else math.nan
            for u in layout.units:
                if math.isfinite(base):
                    break
                if u.zone == z:
                    s = self.collector.states.get((umap.get(u.id) or {}).get("proxy", ""))
                    if s:
                        base = _num((s.get("attributes") or {}).get("temperature"))
                        if math.isfinite(base):
                            break
            if not math.isfinite(base):
                base = cfg.comfort.get(z, math.nan)
            tg = np.array(res.target.get(z, [math.nan] * N), float)
            over = np.isfinite(tg)
            if not math.isfinite(base) and not over.any():
                continue
            normal = base + np.array(res.offset[z])
            comfort[z] = np.where(over, tg, normal if math.isfinite(base) else np.nanmax(tg))  # no cost there without a base
            fl = []
            for k, f in enumerate(res.function[z]):
                if over[k]:  # a calendar target goes up or down from what the room would have
                    f = f if f in OVERRIDE_FUNCTIONS else "override-up" if not math.isfinite(normal[k]) or tg[k] >= normal[k] else "override-down"
                    fl.append(OVERRIDE_FUNCTIONS[f])
                else:
                    fl.append(none if not math.isfinite(base) else fns.get(f) or next(iter(fns.values())))
            functions[z] = fl

        units = []
        uncontrolled = set()  # units the optimizer cannot run at all: off, unknown, or run by their own thermostat
        for u in layout.units:
            m = umap.get(u.id) or {}
            ps = self.collector.states.get(m.get("proxy", ""))
            req = self.requests.get(m.get("proxy", ""))
            allowed = ~np.array(res.locked[u.id])
            mode_now = ps.get("state") if ps else None
            note = None
            anyway = cfg.shadow and u.id in cfg.shadow_units  # planned whatever the proxy does
            if anyway:
                pass
            elif ps is None:
                allowed[:] = False
                note = "proxy not found"
            elif mode_now in OFF_STATES:
                allowed[:] = False
                note = "proxy is off"
            elif not cfg.shadow and mode_now != "auto":
                allowed[:] = False
                note = f"proxy in {mode_now}, not auto"
            if note:
                uncontrolled.add(u.id)
            if u.zone in open_zone:
                allowed &= starts_min >= st.window_assume_open_min
            over = self._run_over.get(u.id)
            if u.kind == "heater" and over is not None and not self.overrides.run_for(u.id, now_ms):
                rest = st.heater_off_after_run_min - (now_ms - over) / MIN
                if rest > 0:  # just after its run: off a moment (where that lasts past a step's middle)
                    allowed &= starts_min + np.diff(t) / MIN / 2 >= rest
            attrs = (ps or {}).get("attributes") or {}
            modes = tuple(x for x in attrs.get("hvac_modes", ["heat", "cool"]) if x in ("heat", "cool")) or ("heat",)
            lo, hi = 0, max(0, u.levels - 1)
            if req and u.kind == "ac":
                off = int(req.body.get("fan_mode_offset") or 0)
                lo, hi = max(0, off), max(max(0, off), min(hi, hi + off))
            running = attrs.get("hvac_action") in ("heating", "cooling")
            run_mode = {"heating": "heat", "cooling": "cool"}.get(attrs.get("hvac_action")) or (req.body.get("run_mode") if req else None)
            since = 1e9
            last = (req.body.get("last_switch") if req else None) or (ps or {}).get("last_changed")
            if last:
                try:
                    since = (now_ms - datetime.fromisoformat(str(last).replace("Z", "+00:00")).timestamp() * 1000) / MIN
                except ValueError:
                    pass
            told = self._answered.get(u.id)
            if told and now_ms - told[2] < 3 * MIN and not cfg.shadow:
                # what it was last told: the proxy's state can lag the answer by its tick
                running, since = told[0], (now_ms - told[1]) / MIN
                run_mode = (told[3] if len(told) > 3 else None) or run_mode
            forced = None if u.id in uncontrolled else self.overrides.forced(u.id, t)
            if u.id in uncontrolled and self.overrides.run_for(u.id, now_ms):
                info["notes"].append(f"{u.name} is asked to run, but {note}")
            caps = np.array([np.nan if c is None else float(c) for c in res.max_level.get(u.id, [None] * N)])
            caps = np.fmin(caps, self.overrides.caps(u.id, u.zone, t, now_ms, reach))  # a run's or a target's "no higher than"
            if u.kind == "ac":
                ex = self.explore_caps(layout.units.index(u), u.levels, t, tz)
                if ex is not None:  # trying every level: the highest allowed takes turns
                    caps = np.where(np.isfinite(ex), np.fmin(caps, np.maximum(ex, lo)), caps)
            units.append(mpc.UnitSpec(u.id, u.kind, u.zone, levels=(lo, hi), allowed=allowed, on=running,
                                      since_min=max(0.0, since), modes=modes, forced=forced, hold=hold and note is None,
                                      run_mode=run_mode if running else None,
                                      max_level=caps if u.kind == "ac" and np.isfinite(caps).any() else None))
            proxies[u.id] = {"proxy": m.get("proxy"), "state": mode_now, "note": note, "levels": [lo, hi], "anyway": anyway,
                             "running": running, "comfort": comfort.get(u.zone, [None])[0] if u.zone in comfort else None}

        # A room whose units are all off is not the plan's to keep warm: pricing its
        # comfort would only have the plan heat the neighbours to warm it through
        # the hallway. (A scheduled lockout is different: heating ahead of it is fair.)
        for z in list(comfort):
            here = [u.id for u in layout.units if u.zone == z]
            if here and all(uid in uncontrolled for uid in here):
                if np.isfinite(res.target.get(z, [math.nan])).any():
                    info["notes"].append(f"override in {layout.zones[layout.zone_index(z)].name}: "
                                         f"{proxies[here[0]]['note']}, so nothing there can heat it")
                del comfort[z], functions[z]
                info.setdefault("no_comfort", {})[z] = proxies[here[0]]["note"]
                for uid in here:
                    proxies[uid]["comfort"] = None
        airing = None
        if cfg.airing.enabled and self.aired_zones(layout):
            airing, info["airing"] = self.airing_spec(now_ms, t, comfort, x0, layout, tz, events)
        venting = None
        if cfg.airing.venting and self.aired_zones(layout):
            venting = self.venting_spec(now_ms, t, comfort, x0, layout, res, open_zone, st)
            if venting.open_now.any():  # open everywhere aired: the venting's own, and the plan says until when
                for j, z in enumerate(layout.window_zones):
                    if z in venting.tref:
                        win[:, j] = 0.0
        out_since = None  # how long the outdoor unit has run, by the history: the units' own times miss one taking over from another
        if any(u.on for u in units if u.kind == "ac"):
            try:
                out_since = outdoor_run_min(self.store, self.mapping(), layout, now_ms, st.min_run_min + 5)
            except Exception:
                log.exception("how long the outdoor unit has run")
        pr = mpc.Problem(sysm, t, dist, win, price, x0, comfort, functions, units, st, airing, venting, outdoor_since_min=out_since)
        info["overrides"] = self.overrides.list()
        info["ghi"] = (ghi * 1000).round(0).tolist()  # W/m²
        info["cloud"] = (cloud * 100).round(0).tolist()  # %
        info.update({"units": proxies, "schedule": {"function": res.function, "source": res.source, "offset": res.offset,
                                                    "target": {z: [None if not math.isfinite(v) else v for v in a] for z, a in res.target.items()},
                                                    "max_level": res.max_level,
                                                    "locked": res.locked}, "x0": x0.tolist(), "trained": self.params is not None})
        return pr, info

    # ---- airing ----
    def aired_zones(self, layout: Layout) -> list[str]:
        """The window rooms aired with the others (and opened to cool): all but those left out."""
        out = set(self.cfg.airing.not_aired or ())
        return [z for z in layout.window_zones if z not in out]

    def airing_done_today(self, now_ms: float, tz) -> tuple[int, float | None]:
        """Airings since midnight, from the window sensors: stretches with windows open
        in at least half the window rooms, for long enough (one tilted window is not
        the apartment aired); and when the last one ended. A suggestion under way
        counts too, so the next plan does not suggest another before it is over."""
        a = self.cfg.airing
        midnight = datetime.fromtimestamp(now_ms / 1000, tz).replace(hour=0, minute=0, second=0, microsecond=0)
        t0 = int(midnight.timestamp() * 1000)
        spans = []
        zmap = self.cfg.mapping.get("zones") or {}
        rooms = [zid for zid in self.aired_zones(self.cfg.layout_obj()) if (zmap.get(zid) or {}).get("windows")]
        for zid in rooms:
            for w in zmap[zid]["windows"]:
                rows = self.store.rows(w, t0, int(now_ms))
                for r, nxt in zip(rows, rows[1:] + [[now_ms, None]]):
                    if r[1] == "on":
                        spans.append((max(r[0], t0), nxt[0], zid))
        spans.sort()
        merged = []  # [start, end, rooms]
        for a0, b0, zid in spans:
            if merged and a0 <= merged[-1][1] + 2 * MIN:
                merged[-1][1] = max(merged[-1][1], b0)
                merged[-1][2].add(zid)
            else:
                merged.append([a0, b0, {zid}])
        enough = math.ceil(len(rooms) / 2)
        done = [m[:2] for m in merged if len(m[2]) >= enough and m[1] - m[0] >= max(3, a.duration_min / 2) * MIN]
        cur = self.airing_now
        if cur and cur[0] <= now_ms < cur[1]:
            if not any(m[0] < cur[1] and m[1] > cur[0] - 2 * MIN for m in done):
                done.append([cur[0], cur[1]])
            done[-1][1] = max(done[-1][1], cur[1])
        return len(done), (done[-1][1] if done else None)

    def airing_spec(self, now_ms: float, t: np.ndarray, comfort: dict, x0: np.ndarray, layout: Layout, tz,
                    events: list[dict]) -> tuple[mpc.Airing | None, dict]:
        """When the plan may air: on the half hours, outside the 'no airing' times,
        as many a day as set, and apart enough."""
        cfg = self.cfg
        a = cfg.airing
        D = int(a.duration_min * MIN)
        gap = a.min_gap_h * 3.6e6
        grid = 30 * MIN
        end = int(t[-1])
        done, last = self.airing_done_today(now_ms, tz)
        today = datetime.fromtimestamp(now_ms / 1000, tz).date()
        info = {"done_today": done, "per_day": a.per_day, "duration_min": a.duration_min}
        skip = self.airing_skipped(now_ms)
        if skip:
            info["skipped_until"] = skip
        # every half hour from now to the end of the plan's last day, to see each day's allowed times whole
        last_day = datetime.fromtimestamp(end / 1000, tz).date()
        day_end = datetime.combine(last_day, datetime.min.time(), tz) + timedelta(days=1)
        starts = list(range(int(math.ceil(now_ms / grid) * grid), int(day_end.timestamp() * 1000), grid))
        if not starts:
            return None, info
        s_dt = [datetime.fromtimestamp(x / 1000, tz) for x in starts]
        e_dt = [datetime.fromtimestamp((x + D) / 1000, tz) for x in starts]
        blocked = resolve(s_dt, e_dt, [], [], {}, cfg.rule_objs(), events).no_airing
        cand, groups, by_day = [], [], {}
        for x, d, no in zip(starts, s_dt, blocked):
            if no or x < skip or (last is not None and d.date() == today and x - last < gap):
                continue
            by_day.setdefault(d.date(), []).append(x)
        for day, xs in sorted(by_day.items()):
            due = a.per_day - (done if day == today else 0)
            if due <= 0 or xs[-1] + D > end:
                continue  # done, or the day's allowed times run past the plan: planned later
            idx = list(range(len(cand), len(cand) + len(xs)))
            cand += [(x, x + D) for x in xs]
            # no more than fit the day's allowed times the gap apart (else no plan with airing at all)
            fit, prev = 1, xs[0]
            for x in xs[1:]:
                if x - prev >= gap:
                    fit, prev = fit + 1, x
            groups.append((idx, min(due, fit)))
        if not cand:
            info["none"] = "done today" if done >= a.per_day else "no allowed time in the plan"
            return None, info
        N = len(t) - 1
        tref = {z: self.expected_air(t, z, layout, x0) for z in self.aired_zones(layout)}
        return mpc.Airing(cand=cand, groups=groups, min_gap_ms=gap, tref=tref), info

    def expected_air(self, t: np.ndarray, z: str, layout: Layout, x0: np.ndarray) -> np.ndarray:
        """The air temperature a room is expected to have: as the last plan had it, else as it is
        now. What an open window lets out is reckoned from it (not from the comfort temperature:
        an office in frost protection at 16 °C loses far less than one at 21 °C would)."""
        N = len(t) - 1
        base = np.full(N, float(x0[layout.zone_index(z)]))
        prev = self.state.plan
        if prev is not None and z in prev.temp and time.time() * 1000 - self.state.created < 15 * MIN:
            ref = np.interp(t[:-1], prev.t, prev.temp[z], right=np.nan)
            base = np.where(np.isfinite(ref), ref, base)
        return base

    def airing_skipped(self, now_ms: float) -> float:
        """Until when no airing is to be suggested (someone said not now), 0 if not."""
        until = float((self.store.get("airing_skip") or {}).get("until") or 0)
        return until if until > now_ms else 0.0

    async def skip_airing(self, until_ms: float | None) -> None:
        """No airing suggested before until_ms (None: suggest again), and plan so at once."""
        self.store.put("airing_skip", {"until": int(until_ms)} if until_ms else {})
        if until_ms and self.airing_now and self.airing_now[0] < until_ms:
            self.airing_now = None  # the one suggested (or under way) is the one skipped
        asyncio.create_task(self.replan(fresh=True))

    def venting_spec(self, now_ms: float, t: np.ndarray, comfort: dict, x0: np.ndarray, layout: Layout, res,
                     open_zone: set, st: mpc.Settings) -> mpc.Venting:
        """Windows open to cool: when the rules allow, every window room at once; open
        everywhere now, they stay open their first minutes. The exchange is reckoned from
        the temperatures the last plan expected (the air the windows will meet), else
        from the comfort temperature."""
        N = len(t) - 1
        starts_min = (t[:-1] - now_ms) / MIN
        allowed = ~np.array(res.no_venting, bool)
        open_now = np.zeros(N)
        aired = self.aired_zones(layout)
        if aired and open_zone >= set(aired):
            open_now[starts_min < st.window_assume_open_min] = 1.0
            allowed |= open_now > 0
        tref = {z: self.expected_air(t, z, layout, x0) for z in aired}
        return mpc.Venting(allowed=allowed, open_now=open_now, hassle=self.cfg.airing.vent_hassle_eur, tref=tref)

    def windows_open(self) -> dict[str, float]:
        """Window rooms with a window open now -> since when (ms)."""
        zmap = self.cfg.mapping.get("zones") or {}
        out = {}
        for zid in self.cfg.layout_obj().window_zones:
            for w in (zmap.get(zid) or {}).get("windows") or []:
                s = self.collector.states.get(w) or {}
                if s.get("state") == "on":
                    try:
                        since = datetime.fromisoformat(str(s.get("last_changed")).replace("Z", "+00:00")).timestamp() * 1000
                    except ValueError:
                        since = time.time() * 1000
                    out[zid] = min(out.get(zid, since), since)
        return out

    def close_suggestion(self, plan: mpc.Plan, info: dict, now: float) -> tuple[float | None, str, bool]:
        """When open windows are best closed, and why; None when they may stay open. And whether
        they are open to cool now, as the plan has it."""
        open_w = self.windows_open()
        if not open_w:
            return None, "all closed", False
        a = self.cfg.airing
        cur = self.airing_now
        later = float((self.store.get("close_later") or {}).get("until") or 0)
        if cur and cur[0] <= now < cur[1]:
            at, why = cur[1], "the airing is over"
        elif plan.vent is not None and (k := plan.step_at(now)) is not None and plan.vent[k] >= VENT_OPEN:
            j = next((j for j in range(k, len(plan.vent)) if plan.vent[j] < VENT_OPEN), None)
            if j is None:
                return None, "as far as the plan reaches", True
            return max(float(plan.t[j]), later), self.vent_end_reason(plan, info, j), True
        else:
            layout = self.cfg.layout_obj()
            tin = np.nanmean([self.live((self.cfg.mapping.get("zones") or {}).get(z, {}).get("thermometer")) for z in open_w])
            tout = float((info.get("tout") or [np.nan])[0])
            if not np.isfinite(tin) or not np.isfinite(tout):
                at, why = min(open_w.values()) + a.duration_min * MIN, "aired long enough"
            elif tout > tin and plan.mode == "cool":
                at, why = now, "warmer outside than in"
            elif tout < tin and plan.mode == "heat":
                at, why = min(open_w.values()) + a.duration_min * MIN, "aired long enough, more only lets the heat out"
            else:
                return None, "the outside air helps now", False
        return max(at, later), why, False

    def vent_end_reason(self, plan: mpc.Plan, info: dict, j: int) -> str:
        """Why the plan has the windows opened to cool closed at step j: the rooms are as cool as
        wanted then, or it is hardly cooler outside than in, or else more would cost more than it saves
        (the heat let out heated back later, the bother of opening)."""
        zs = [z for z in self.aired_zones(self.cfg.layout_obj()) if z in plan.temp]
        over = [float(plan.temp[z][j]) - float(plan.comfort[z][min(j, len(plan.comfort[z]) - 1)]) for z in zs if z in plan.comfort]
        over = [x for x in over if math.isfinite(x)]
        if over and max(over) <= 1.0:
            return "the rooms are cool enough then"
        tout = info.get("tout") or []
        if zs and tout and float(tout[min(j, len(tout) - 1)]) >= float(np.mean([plan.temp[z][j] for z in zs])) - 1.0:
            return "it is hardly cooler outside then"
        return "longer would cost more than it saves"

    async def publish_windows(self, plan: mpc.Plan, info: dict) -> None:
        """Two sensors: when to open the windows to cool (venting), and when to close open ones."""
        a = self.cfg.airing
        if not hasattr(self.ha, "set_state") or not self.ha.connected.is_set():
            return
        now = time.time() * 1000
        iso = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()
        layout = self.cfg.layout_obj()
        names = {z.id: z.name for z in layout.zones}
        at, why, venting = self.close_suggestion(plan, info, now)
        open_w = self.windows_open()
        if not open_w and (self.store.get("close_later") or {}).get("until"):
            self.store.put("close_later", {})  # closed: the next opening starts afresh
        info["windows"] = {"open": sorted(open_w), "close_at": at, "reason": why, "venting": venting}
        want = {a.close_sensor: (iso(at) if at else "unknown",
                                 {"friendly_name": "Climate optimizer: close windows", "device_class": "timestamp",
                                  "icon": "mdi:window-closed-variant", "rooms": [names[z] for z in sorted(open_w)], "reason": why,
                                  "since": iso(min(open_w.values())) if open_w else None})}
        periods = []
        if plan.vent is not None:
            on = plan.vent >= VENT_OPEN
            k = 0
            while k < len(on):
                if on[k]:
                    j = k
                    while j < len(on) and on[j]:
                        j += 1
                    periods.append([int(plan.t[k]), int(plan.t[j])])
                    k = j
                else:
                    k += 1
        info["venting"] = {"periods": periods}
        if a.venting:
            nxt = next((p for p in periods if p[1] > now), None)
            attrs = {"friendly_name": "Climate optimizer: open windows to cool", "device_class": "timestamp",
                     "icon": "mdi:window-open-variant", "rooms": [z.name for z in layout.zones if z.id in self.aired_zones(layout)]}
            if nxt and not (open_w and nxt[0] <= now):
                state = iso(max(nxt[0], now))
                attrs["until"] = iso(nxt[1])
            else:
                state = "unknown"
                attrs["reason"] = "open now, to cool" if nxt else "none in the plan"
                if nxt:
                    attrs["until"] = iso(nxt[1])
            want[a.vent_sensor] = (state, attrs)
        elif self._published.get(a.vent_sensor):
            want[a.vent_sensor] = ("unknown", {"friendly_name": "Climate optimizer: open windows to cool", "reason": "venting is off"})
        for eid, (state, attrs) in want.items():
            key = json.dumps([state, attrs], sort_keys=True)
            if self._published.get(eid) == key:
                continue
            try:
                await self.ha.set_state(eid, state, attrs)
                self._published[eid] = key
            except Exception as e:
                log.warning("window sensor %s: %s", eid, e)

    def window_changed(self, eid: str) -> None:
        """A window opened or closed: plan again soon (the units there, and when to close).
        Opened, once it has been open a moment: stepping onto the balcony changes nothing."""
        opened = (self.collector.states.get(eid) or {}).get("state") == "on"
        wait = max(15.0, self.cfg.settings_obj().window_open_after_min * 60 + 5) if opened else 15.0
        # several windows within a while: one plan, once the last of them counts
        self._window_due = max(getattr(self, "_window_due", 0.0), time.time() + wait)
        if self._window_task is not None and not self._window_task.done():
            return

        async def later():
            while (left := self._window_due - time.time()) > 0:
                await asyncio.sleep(left)
            await self.replan(fresh=True)

        self._window_task = asyncio.create_task(later())

    async def publish_airing(self, plan: mpc.Plan, info: dict) -> None:
        """The next suggestion as a sensor in Home Assistant, for its own automations."""
        a = self.cfg.airing
        if not a.sensor or not hasattr(self.ha, "set_state") or not (a.enabled or self._airing_sent):
            return
        now = time.time() * 1000
        cur = self.airing_now
        if not a.enabled:
            nxt = None
        elif cur and cur[0] <= now < cur[1] and cur[0] >= self.airing_skipped(now):
            nxt = cur  # under way: it stays the suggestion until it is over
        else:
            nxt = next(((s0, e0) for s0, e0 in plan.airing if e0 > now), None)
        self.airing_now = nxt
        ai = info.setdefault("airing", {})
        ai["suggested"] = list(nxt) if nxt else None
        layout = self.cfg.layout_obj()
        attrs = {"friendly_name": "Climate optimizer: airing", "device_class": "timestamp", "icon": "mdi:window-open-variant",
                 "duration_min": a.duration_min, "rooms": [z.name for z in layout.zones if z.id in self.aired_zones(layout)],
                 "done_today": ai.get("done_today")}
        if nxt:
            state = datetime.fromtimestamp(nxt[0] / 1000, timezone.utc).isoformat()
            attrs["end"] = datetime.fromtimestamp(nxt[1] / 1000, timezone.utc).isoformat()
            if tuple(nxt) in plan.airing and plan.airing_cost is not None:
                attrs["extra_cost_eur"] = round(plan.airing_cost, 3)  # all of the plan's airings together
        else:
            state = "unknown"
            skip = self.airing_skipped(now)
            attrs["reason"] = ("airing suggestions are off" if not a.enabled
                               else f"skipped until {datetime.fromtimestamp(skip / 1000, self.tz()).strftime('%H:%M')}" if skip
                               else ai.get("none") or "none in the plan yet")
            if skip:
                attrs["skipped_until"] = datetime.fromtimestamp(skip / 1000, timezone.utc).isoformat()
        try:
            await self.ha.set_state(a.sensor, state, attrs)
            self._airing_sent = a.enabled
        except Exception as e:  # the plan stands without it
            log.warning("airing sensor: %s", e)

    # ---- planning ----
    LEAD_DEFAULT_S = 150.0  # half a step, until a few plans have shown how long they take
    LEAD_RANGE_S = (60.0, 270.0)

    def plan_lead(self, st: mpc.Settings | None = None) -> float:
        """How long before each five-minute mark the plan on the clock starts: as set, else
        the slower plans of late and half as much again, and half a minute to spare.
        Long enough that the plan is there when the step it decides begins, short enough
        that it decides on readings as fresh as can be."""
        st = st or self.cfg.settings_obj()
        if st.plan_lead_s and st.plan_lead_s > 0:
            return float(np.clip(st.plan_lead_s, 30.0, 290.0))
        took = list(self._plan_took)
        if len(took) < 3:
            return self.LEAD_DEFAULT_S
        return float(np.clip(1.5 * np.percentile(took, 90) + 30.0, *self.LEAD_RANGE_S))

    async def replan(self, fresh: bool = False) -> None:
        """Plan now. With one already running, its plan will do, unless fresh:
        then plan once more after it, from the state as it is now (a setting
        changed, the calendar was read, someone asked). On the clock (not fresh),
        the step under way is left as it runs."""
        if self.lock.locked() and not fresh:
            async with self.lock:
                return
        self.waiting += 1
        try:
            await self.lock.acquire()
        finally:
            self.waiting -= 1
        try:
            await self._replan_locked(fresh)
        finally:
            self.planning = None
            self.lock.release()

    async def _replan_locked(self, fresh: bool) -> None:
        now = time.time() * 1000
        t_begin = time.time()
        self.planning = {"since": int(now), "stage": "fetching", "asked": fresh}
        solves: list = []  # [what for, seconds, status] of each solve
        took = {"limit": float(self.cfg.settings_obj().time_limit_s), "solves": solves}  # how long it took, kept with the plan
        try:
            inputs = await self.fetch(now)
            self.planning["stage"] = "building"
            pr, info = await asyncio.to_thread(self.build_problem, now, inputs, not fresh)
            took["limit"] = float(pr.settings.time_limit_s)
            # how many steps, and how many of them decided on or off (the rest as shares)
            took["steps"] = [int(pr.N), int(((pr.t[:-1] - pr.t[0]) < pr.settings.binary_h * 3.6e6).sum())]
            info["steps"] = took["steps"]
            self.planning["stage"] = "solving"
            t_solve = time.time()
            # from the last plan, moved on to now, unless older than a quarter of an hour or for other
            # units. A plan asked for after a change (a window, an override, a run) starts from it too
            # (what can no longer be is put right: a room's units off while its window is open), but
            # does not stop early on it: only once something better is found
            prev = self.state.plan
            if prev is None or now - (self.state.created or 0) > 15 * MIN or set(prev.share) != {u.id for u in pr.units}:
                prev = None
            plan = await asyncio.to_thread(mpc.solve, pr, solves, prev, not fresh)
            info["solve_seconds"] = round(time.time() - t_solve, 1)  # every solve of this plan, not only the chosen one
            info["plan_seconds"] = round(time.time() - t_begin, 1)  # and fetching and building it
            info["solves"] = solves
            self._plan_took.append(info["plan_seconds"])
        except Exception as e:
            log.exception("planning failed")
            self.state.error = str(e)
            self.store.add_plan(int(now), {"failed": str(e)[:300], "seconds": round(time.time() - t_begin, 1), **took})
            return
        info["forecast"] = {"t": inputs["forecast"]["t"].tolist(), "temp": inputs["forecast"]["temp"].tolist(),
                            "cloud": inputs["forecast"]["cloud"].tolist()}
        try:  # when the outdoor unit will defrost, as the frost on it grows with the plan
            info["frost"] = await asyncio.to_thread(self.frost_forecast, plan, pr, inputs, now)
        except Exception:
            log.exception("frost forecast")
            info["frost"] = None
        info["tout"] = pr.dist[:, DIST.index("tout")].round(2).tolist()
        if any(u.kind == "ac" for u in pr.units):  # the outdoor unit's efficiency at a middling heat, for comparison
            qref = mpc.reference_heat(pr.sys.params)
            info["cop_ref"] = {"kw": qref, "cop": [None if not math.isfinite(v) else round(float(v), 2) for v in
                                                   mpc.reference_cop(pr.sys.params, plan.mode, pr.dist[:, DIST.index("tout")], qref)]}
        info["sun"] = pr.dist[:, 1:5].sum(axis=1).round(3).tolist()
        info["prices"] = inputs["prices"]
        self.state = PlanState(plan=plan, created=now, error=None, info=info)
        await self.publish_airing(plan, info)
        await self.publish_windows(plan, info)
        await self.publish_overrides()
        self._arm()
        self.record_forecast(plan, now)
        self.store.put("plan", {"plan": plan.to_dict(), "info": info, "created": now})
        k1 = min(len(plan.t) - 1, int(np.searchsorted(plan.t, now + 2 * 3.6e6)))
        self.store.add_plan(int(now), {
            "mode": plan.mode, "cost": plan.cost, "times": [int(x) for x in plan.t[:k1 + 1]],
            "temp": {z: [round(float(v), 2) for v in a[:k1 + 1]] for z, a in plan.temp.items()},
            "on": {u: bool(a[0]) for u, a in plan.on.items()},
            "seconds": info["plan_seconds"], **took,
        })
        log.info("plan: %s, %.2f € over %.0f h, %.1f s (%s)", plan.mode, plan.cost["total"], (plan.t[-1] - plan.t[0]) / 3.6e6,
                 info.get("solve_seconds", plan.seconds), plan.status)

    # ---- away: every room in one comfort function for a while ----
    def away(self, now_ms: float | None = None) -> dict | None:
        """{"function", "until", "since"} while away; None otherwise (and once over)."""
        a = self.store.get("away") or {}
        now_ms = now_ms if now_ms is not None else time.time() * 1000
        if not a.get("until"):
            return None
        if a["until"] <= now_ms:
            self.store.put("away", {})
            return None
        return a

    async def set_away(self, function: str | None, until_ms: float | None) -> dict | None:
        """Away until then, every room in that comfort function (None: back home); planned at once."""
        if function is None or until_ms is None:
            self.store.put("away", {})
        else:
            self.store.put("away", {"function": function, "until": int(until_ms), "since": int(time.time() * 1000)})
        asyncio.create_task(self._after_change([u.id for u in self.cfg.layout_obj().units]))
        return self.away()

    def away_specs(self, now_ms: float, tz) -> list[dict]:
        """Away as rules for resolve(): every room in its function and no airing, above the rules
        and the calendar, below a room's override (one asked for meanwhile still holds)."""
        a = self.away(now_ms)
        if not a:
            return []
        span = {"start": datetime.fromtimestamp(now_ms / 1000 - 60, tz), "end": datetime.fromtimestamp(a["until"] / 1000, tz),
                "name": "Away", "priority": 15_000, "calendar": False}
        return [{**span, "action": "comfort", "zones": [], "function": a["function"]}, {**span, "action": "no_airing"}]

    # ---- overrides ----
    def _levels_now(self, uid: str, unit, k: int | None) -> tuple[int, int]:
        """The fan levels allowed now: the proxy's, and no higher than a quiet-time rule says."""
        lo, hi = self.state.info.get("units", {}).get(uid, {}).get("levels", [0, unit.levels - 1])
        caps = (self.state.info.get("schedule") or {}).get("max_level", {}).get(uid) or []
        if k is not None and k < len(caps) and caps[k] is not None:
            hi = min(hi, int(caps[k]))
            lo = min(lo, hi)
        ov = self.overrides.cap_now(uid, getattr(unit, "zone", None), time.time() * 1000)
        if ov is not None:  # a run or a room's target asked for no higher
            hi = min(hi, int(ov))
            lo = min(lo, hi)
        plan = self.state.plan
        if k is not None and plan is not None and getattr(unit, "kind", "ac") == "ac":  # trying every level: its turn
            ids = [u.id for u in self.cfg.layout_obj().units]
            ex = self.explore_caps(ids.index(uid), unit.levels, plan.t, self.tz()) if uid in ids else None
            if ex is not None and k < len(ex) and np.isfinite(ex[k]):
                hi = min(hi, max(int(ex[k]), lo))
        return lo, hi

    def _run_answer(self, uid: str, run, body: dict, now_ms: float, valid: str) -> dict:
        """A unit asked to run: on, whatever the plan says, and past the proxy's own
        minimum cycle (force), until the run is over."""
        layout, params = self.model()
        unit = next(u for u in layout.units if u.id == uid)
        plan, k = self.state.plan, None
        if plan is not None and now_ms - self.state.created <= 15 * MIN:
            k = plan.step_at(now_ms)
        modes = [m for m in body.get("modes", ["heat", "cool"]) if m in ("heat", "cool")] or ["heat"]
        mode = "heat" if unit.kind == "heater" else plan.mode if plan is not None and plan.mode in modes else modes[0]
        until = datetime.fromtimestamp(run.end / 1000, self.tz()).strftime("%H:%M")
        answer = {"hvac_mode": mode, "valid_until": valid, "force": True, "reason": f"asked to run until {until}"}
        decision = {"on": True, "mode": mode, "run": True}
        if unit.kind == "ac":
            lo, hi = self._levels_now(uid, unit, k)
            level = lo
            if k is not None and plan.share[uid][k] >= 0.5:  # the plan knows the run: its heat, as a level
                tl = self.state.info.get("tout", [5.0])
                target = abs(float(plan.heat[uid][k])) / max(float(plan.share[uid][k]), 1e-6)
                self.dispatcher.hold_min = self.cfg.settings_obj().level_hold_min
                level = self.dispatcher.level(params, uid, mode, target, float(tl[min(k, len(tl) - 1)]), (lo, hi), now_ms)
            answer["fan_level"] = decision["level"] = level
        if self.cfg.shadow:
            answer = {"follow": False, "reason": "shadow: would run until " + until}
        decision["follow"] = answer.get("follow", True)
        self.store.add_decision(int(now_ms // MIN * MIN), uid, decision)
        self._note_answer(uid, answer, now_ms)
        return answer

    def _note_answer(self, uid: str, answer: dict, now_ms: float) -> None:
        if answer.get("follow", True) is False or "hvac_mode" not in answer:
            return
        on = answer["hvac_mode"] != "off"
        told = self._answered.get(uid)
        same = told and told[0] == on and (not on or (told[3] if len(told) > 3 else None) == answer["hvac_mode"])
        since = told[1] if same else now_ms
        self._answered[uid] = [on, since, now_ms, answer["hvac_mode"] if on else None]

    async def poke(self, unit_ids) -> None:
        """Have the units' proxies ask now rather than at their next tick
        (homeassistant.update_entity; a proxy too old for it asks at its tick)."""
        umap = self.cfg.mapping.get("units") or {}
        ids = [p for u in unit_ids if (p := (umap.get(u) or {}).get("proxy"))]
        if not ids or not self.ha.connected.is_set():
            return
        try:
            await self.ha.service("homeassistant", "update_entity", target={"entity_id": ids})
        except Exception as e:
            log.warning("could not refresh %s: %s", ", ".join(ids), e)

    async def add_override(self, kind: str, now_ms: float, **kw):
        """A new override: planned at once, and the proxies told."""
        layout = self.cfg.layout_obj()
        if kind == "run":
            o = self.overrides.add_run(kw["unit"], kw["minutes"], now_ms, kw.get("source", "ui"), kw.get("max_level"))
            await self.poke([o.unit])  # the answer is 'on' already; the plan follows
            asyncio.create_task(self._after_change([]))
        else:
            zm = (self.cfg.mapping.get("zones") or {}).get(kw["zone"]) or {}
            o = self.overrides.add_target(kw["zone"], kw["target"], now_ms, self.live(zm.get("thermometer")),
                                          kw.get("ready_at"), kw.get("hold_min", 0.0), kw.get("until"), kw.get("source", "ui"),
                                          kw.get("max_level"))
            asyncio.create_task(self._after_change([u.id for u in layout.units if u.zone == o.zone]))
        return o

    async def cancel_override(self, **kw) -> list:
        gone = self.overrides.cancel(**kw)
        if gone:
            layout = self.cfg.layout_obj()
            runs = [o.unit for o in gone if o.kind == "run"]
            for u in runs:
                self._run_over[u] = time.time() * 1000
            heaters = [u.id for u in layout.units if u.id in runs and u.kind == "heater"]
            await self.poke(heaters)  # a heater goes off at once; the plan follows
            units = set(runs) | {u.id for o in gone if o.zone for u in layout.units if u.zone == o.zone}
            # plan without it, then the proxies hear it: off if that is the plan, without first
            # switching off what the plan would have on again a few seconds later
            asyncio.create_task(self._after_change(sorted(units)))
        return gone

    async def _after_change(self, units: list[str]) -> None:
        await self.replan(fresh=True)
        await self.poke(units)

    def _arm(self) -> None:
        """Wake when an override ends by the clock, so its proxies hear at once."""
        nxt = self.overrides.next_change(time.time() * 1000)
        if self._wake is not None and not self._wake.done() and self._wake is not asyncio.current_task():
            self._wake.cancel()  # (not itself: it is the one replanning, and pokes after)
        if nxt is None:
            return

        async def wake():
            await asyncio.sleep(max(0.0, (nxt - time.time() * 1000) / 1000) + 0.5)
            done = [o.unit for o in self.overrides.items if o.kind == "run" and (o.end or 0) <= time.time() * 1000]
            for u in done:
                self._run_over[u] = time.time() * 1000
            await self.poke(done)  # the plan already has what comes after the run's end
            before = {o.unit or o.zone for o in self.overrides.items}
            layout = self.cfg.layout_obj()
            await self.replan(fresh=True)  # ticks the overrides: the one ending goes
            after = {o.unit or o.zone for o in self.overrides.items}
            ended = before - after
            await self.poke([u.id for u in layout.units if u.id in ended or u.zone in ended])

        self._wake = asyncio.create_task(wake())

    async def publish_overrides(self) -> None:
        """A sensor per room and unit with an override, in Home Assistant: the target
        (or on) while it holds, off after. Set when it changes."""
        if not hasattr(self.ha, "set_state") or not self.ha.connected.is_set():
            return
        layout = self.cfg.layout_obj()
        iso = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat() if ms else None
        want = {}
        for z in layout.zones:
            o = next((x for x in self.overrides.items if x.kind == "target" and x.zone == z.id), None)
            attrs = {"friendly_name": f"Climate optimizer: override {z.name}", "unit_of_measurement": "°C", "icon": "mdi:thermometer-chevron-up"}
            if o:
                attrs.update(ready_at=iso(o.ready_at), until=iso(o.ends_at()), reached=iso(o.reached), source=o.source)
            want[f"sensor.climate_optimizer_override_{z.id}"] = (f"{o.target:g}" if o else "off", attrs)
        for u in layout.units:
            o = next((x for x in self.overrides.items if x.kind == "run" and x.unit == u.id), None)
            attrs = {"friendly_name": f"Climate optimizer: run {u.name}", "icon": "mdi:timer-play-outline"}
            if o:
                attrs.update(until=iso(o.end), source=o.source)
            want[f"sensor.climate_optimizer_run_{u.id}"] = ("on" if o else "off", attrs)
        for eid, (state, attrs) in want.items():
            key = json.dumps([state, attrs], sort_keys=True)
            if self._published.get(eid) == key:
                continue
            try:
                await self.ha.set_state(eid, state, attrs)
                self._published[eid] = key
            except Exception as e:
                log.warning("override sensor %s: %s", eid, e)
                return

    def record_forecast(self, plan: mpc.Plan, now_ms: float) -> None:
        """The day's first plan, kept: what it expected the units to draw, hour by hour
        and as far as it reached. Set against what they drew, on the History page."""
        tz = self.tz()
        day = datetime.fromtimestamp(now_ms / 1000, tz).date()
        fc = self.store.get("forecasts") or {}
        if day.isoformat() in fc:
            return
        hours, eur = {}, 0.0
        dts = np.diff(plan.t) / 3.6e6
        for k, dt in enumerate(dts):
            a = datetime.fromtimestamp(plan.t[k] / 1000, tz)
            if a.date() != day:
                continue
            h = str(int(a.replace(minute=0, second=0, microsecond=0).timestamp() * 1000))
            hours[h] = hours.get(h, 0.0) + float(plan.electric[k]) * dt
            eur += float(plan.electric[k]) * dt * float(plan.price[k])
        old = (day - timedelta(days=90)).isoformat()
        fc = {d: v for d, v in fc.items() if d >= old}
        fc[day.isoformat()] = {"made": int(now_ms), "hours": {h: round(v, 4) for h, v in hours.items()}, "eur": round(eur, 4)}
        self.store.put("forecasts", fc)

    # ---- answering the proxies ----
    def command(self, body: dict, now_ms: float | None = None) -> dict:
        now_ms = now_ms or time.time() * 1000
        eid = body.get("entity_id", "")
        uid = self.unit_for_proxy(eid)
        if uid is not None:  # what a proxy says about itself is kept only for the optimizer's units
            self.requests[eid] = ProxyRequest(now_ms, body)
            self._note_power(eid, body, now_ms)
            fm = body.get("source_fan_modes")
            if fm:
                known = self.store.get("fan_modes") or {}
                if known.get(eid) != fm:
                    self.store.put("fan_modes", {**known, eid: list(fm)})
        valid = datetime.fromtimestamp((now_ms + 3 * MIN) / 1000, timezone.utc).isoformat()
        if uid is None:
            return {"follow": False, "reason": "not a unit of the optimizer"}
        run = self.overrides.run_for(uid, now_ms)
        if run is not None:
            return self._run_answer(uid, run, body, now_ms, valid)
        over = self._run_over.get(uid)
        pause = self.cfg.settings_obj().heater_off_after_run_min
        layout0 = self.cfg.layout_obj()
        if over is not None and now_ms - over < pause * MIN and any(u.id == uid and u.kind == "heater" for u in layout0.units):
            # a heater's run just over: off at once and for a moment, so the button feels like a switch
            answer = {"hvac_mode": "off", "force": True,
                      "valid_until": datetime.fromtimestamp((over + pause * MIN) / 1000, timezone.utc).isoformat(),
                      "reason": "run over"}
            if self.cfg.shadow:
                answer = {"follow": False, "reason": "shadow: run over"}
            self.store.add_decision(int(now_ms // MIN * MIN), uid, {"on": False, "run_over": True, "follow": answer.get("follow", True)})
            self._note_answer(uid, answer, now_ms)
            return answer
        plan = self.state.plan
        if plan is None or now_ms - self.state.created > 15 * MIN:
            return {"follow": False, "reason": "no current plan" + (f": {self.state.error}" if self.state.error else "")}
        k = plan.step_at(now_ms)
        if k is None:
            return {"follow": False, "reason": "plan does not cover now"}
        layout, params = self.model()
        unit = next(u for u in layout.units if u.id == uid)
        share = float(plan.share[uid][k])
        on = share >= 0.5
        modes = [m for m in body.get("modes", ["heat", "cool"]) if m in ("heat", "cool")]
        mode = "heat" if unit.kind == "heater" else plan.mode
        price = float(plan.price[k]) * 100
        decision: dict = {"on": on, "mode": mode, "price_ct": round(price, 1)}
        if not on or mode not in modes:
            self.dispatcher.reset(uid)
            nxt = next((j for j in range(k + 1, len(plan.t) - 1) if plan.share[uid][j] >= 0.5), None)
            when = (" · next " + datetime.fromtimestamp(plan.t[nxt] / 1000, self.tz()).strftime("%H:%M")) if nxt else ""
            answer = {"hvac_mode": "off", "valid_until": valid, "reason": f"off · {price:.1f} ct/kWh{when}"}
        else:
            target = abs(float(plan.heat[uid][k])) / max(share, 1e-6)
            answer = {"hvac_mode": mode, "valid_until": valid}
            if unit.kind == "ac":
                lo, hi = self._levels_now(uid, unit, k)
                tout = float(self.state.info.get("tout", [5.0])[min(k, len(self.state.info.get("tout", [5.0])) - 1)])
                self.dispatcher.hold_min = self.cfg.settings_obj().level_hold_min
                level = self.dispatcher.level(params, uid, mode, target, tout, (lo, hi), now_ms)
                answer["fan_level"] = level
                decision["level"] = level
            decision["target_kw"] = round(target, 2)
            answer["reason"] = f"{'heat' if mode == 'heat' else 'cool'} {target:.1f} kW · {price:.1f} ct/kWh"
        over = self._run_over.get(uid)
        if over is not None and now_ms - over < 3 * MIN:
            answer["force"] = True  # just after a run: stop now if the plan says so, past the proxy's minimum cycle
        if self.cfg.shadow:
            answer = {"follow": False, "reason": "shadow: would " + answer.get("reason", "")}
        decision["follow"] = answer.get("follow", True)
        self.store.add_decision(int(now_ms // MIN * MIN), uid, decision)
        self._note_answer(uid, answer, now_ms)
        return answer
