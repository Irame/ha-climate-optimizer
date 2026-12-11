"""The service: loops that collect, plan and train, and the HTTP API."""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import gzip
import inspect
import json
import logging
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from . import mpc
from .collector import Collector, tracked_entities
from .comfort import resolve
from .config import DATA, ConfigStore
from .ha import HomeAssistant
from .model.dataset import build_grid, parse_rows, power_kw
from .planner import Planner, ac_running
from .store import Store
from .trainer import Trainer

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
# when these files were last changed: on the Settings page, to see which version runs
BUILD = max(f.stat().st_mtime for f in Path(__file__).parent.rglob("*") if f.suffix in (".py", ".js", ".html", ".css")) * 1000
MIN = 60_000


class Computed:
    """Results that take a while (a month of minutes read and reckoned), kept a few minutes:
    the History page asks for them each time it is shown. Asked for again while being
    worked out, the one answer serves both. A changed setting asks anew (it is in the key)."""

    def __init__(self, ttl_s: float = 300.0, keep: int = 16):
        self.ttl, self.keep = ttl_s, keep
        self.done: dict = {}  # key -> (when, value)
        self.locks: dict = {}

    async def get(self, key, fn, ttl: float | None = None):
        ttl = self.ttl if ttl is None else ttl
        hit = self.done.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        async with self.locks.setdefault(key, asyncio.Lock()):
            hit = self.done.get(key)
            if hit and time.time() - hit[0] < ttl:
                return hit[1]
            val = await asyncio.to_thread(fn)
            self.done[key] = (time.time(), val)
            for k in sorted(self.done, key=lambda k: self.done[k][0])[:-self.keep]:
                self.done.pop(k, None)
                self.locks.pop(k, None)
            return val


class Service:
    def __init__(self, data_dir: Path = DATA, ha: HomeAssistant | None = None):
        self.cfgs = ConfigStore(data_dir / "config.json")
        self.store_path = data_dir / "optimizer.db"
        self.store = Store(self.store_path)
        c = self.cfgs.config
        self.ha = ha or HomeAssistant(c.ha.url, c.ha.token, c.ha.verify_ssl)
        self.collector = Collector(self.ha, self.store)
        self.collector.track(tracked_entities(c.mapping))
        self.planner = Planner(lambda: self.cfgs.config, self.store, self.collector, self.ha)
        self.collector.on_window = self.planner.window_changed
        self.trainer = Trainer(self.planner, str(data_dir / "training.json"))
        self.stop = asyncio.Event()
        self.tasks: list[asyncio.Task] = []
        self.started = time.time()
        self.computed = Computed()

    async def on_connect(self) -> None:
        hc = await self.ha.ha_config()
        self.store.put("ha_config", {k: hc.get(k) for k in ("time_zone", "latitude", "longitude", "version", "location_name")})
        await self.collector.on_connect(self.cfgs.config.history_days)
        asyncio.create_task(self.planner.replan())
        if self.planner.params is None and not self.trainer.running and self.cfgs.config.mapping:
            asyncio.create_task(self.trainer.run())  # first start: learn the apartment from what was backfilled

    async def start(self) -> None:
        self.tasks = [
            asyncio.create_task(self.ha.run(self.on_connect, self.stop)),
            asyncio.create_task(self._every_minute()),
            asyncio.create_task(self._plan_loop()),
            asyncio.create_task(self._train_loop()),
        ]

    async def close(self) -> None:
        self.stop.set()
        for t in self.tasks:
            t.cancel()
        for t in self.tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self.trainer.shutdown()

    async def _every_minute(self) -> None:
        last_prune = 0.0
        while not self.stop.is_set():
            await _sleep_until(self.stop, 60, offset=1)
            if self.ha.connected.is_set():  # cut off, the last values would be written on as if measured
                self.collector.tick()
            if time.time() - last_prune > 6 * 3600:
                last_prune = time.time()
                self.store.prune(int((time.time() - (self.cfgs.config.history_days + 5) * 86400) * 1000))

    async def _plan_loop(self) -> None:
        while not self.stop.is_set():
            # a while before each five-minute mark: the plan is there before the next step begins,
            # and decides it once (a plan made at the mark would decide it again); how long before,
            # from how long plans take (or as set)
            lead = self.planner.plan_lead(self.cfgs.config.settings_obj())
            await _sleep_until(self.stop, 300, offset=300 - lead)
            if self.ha.connected.is_set():
                await self.planner.replan()

    async def _train_loop(self) -> None:
        while not self.stop.is_set():
            await _sleep_until(self.stop, 600, offset=30)
            cfg = self.cfgs.config
            rep = self.planner.report or {}
            kept = self.store.get("model_kept")  # an earlier model chosen again: no nightly training until one by hand
            if self.ha.connected.is_set() and not kept and retrain_due((rep.get("finished") or 0) / 1000, datetime.now(self.planner.tz()), cfg.retrain_hour):
                await self.trainer.run()

    async def config_changed(self, old, new) -> None:
        if (old.ha.url, old.ha.token, old.ha.verify_ssl) != (new.ha.url, new.ha.token, new.ha.verify_ssl):
            self.ha.url, self.ha.token, self.ha.verify_ssl = new.ha.url.rstrip("/"), new.ha.token, new.ha.verify_ssl
            if self.ha._ws is not None:
                await self.ha._ws.close()  # the run loop reconnects with the new settings
        if old.mapping != new.mapping:
            self.collector.track(tracked_entities(new.mapping))
            if self.ha.connected.is_set():
                states = await self.ha.states()
                for s in states:
                    if s["entity_id"] in self.collector.entities:
                        self.collector._meta(s)
                self.store.put("meta", self.collector.meta)
                asyncio.create_task(self.collector.backfill(new.history_days))
        if self.ha.connected.is_set():
            asyncio.create_task(self.planner.replan(fresh=True))


async def _sleep_until(stop: asyncio.Event, period: float, offset: float = 0.0) -> None:
    """Sleep to the next multiple of period (plus offset seconds), or until stop."""
    now = time.time()
    nxt = (now - offset) // period * period + period + offset
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop.wait(), max(0.5, nxt - now))


def create_app(service: Service | None = None, data_dir: Path | None = None) -> FastAPI:
    holder: dict = {}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        svc = service or Service(data_dir or DATA)
        holder["svc"] = svc
        await svc.start()
        yield
        await svc.close()

    app = FastAPI(title="Climate optimizer", lifespan=lifespan)
    # answers compressed: over a VPN or a phone's connection the page, the model's report and a
    # fortnight of history come in a fraction of the time (the diagnostics are compressed already)
    gz = {"minimum_size": 1000, "compresslevel": 5}
    if "exclude_content_types" in inspect.signature(GZipMiddleware.__init__).parameters:
        gz["exclude_content_types"] = ("text/event-stream", "application/gzip")
    app.add_middleware(GZipMiddleware, **gz)

    @app.middleware("http")
    async def fresh_ui(request: Request, call_next):
        """The page and its scripts are revalidated on every load (a cheap 304 when
        unchanged), so after an update the browser shows the new version at once,
        not one it cached by guesswork."""
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    def svc() -> Service:
        return holder["svc"]

    def auth(request: Request):
        token = holder["svc"].cfgs.config.api_token
        if not token:
            return
        h = request.headers.get("authorization", "")
        if h == f"Bearer {token}" or request.query_params.get("token") == token:
            return
        raise HTTPException(401, "token required")

    # ---- for the proxies ----
    @app.post("/api/v1/command", dependencies=[Depends(auth)])
    async def command(body: dict):
        return svc().planner.command(body)

    # ---- for the UI ----
    @app.get("/api/status", dependencies=[Depends(auth)])
    async def status():
        s = svc()
        p = s.planner
        cfg = s.cfgs.config
        now = time.time() * 1000
        layout, _ = p.model()
        units = {}
        full = p.mapping().get("units") or {}
        for u in layout.units:
            m = (cfg.mapping.get("units") or {}).get(u.id) or {}
            req = p.requests.get(m.get("proxy", ""))
            dec = s.store.decisions(int(now - 10 * MIN), int(now) + 1).get(u.id, [])
            ps = s.collector.states.get(m.get("proxy", "")) or {}
            units[u.id] = {"name": u.name, "zone": u.zone, "kind": u.kind, "proxy": m.get("proxy"),
                           "proxy_state": ps.get("state"), "proxy_attrs": ps.get("attributes"),
                           "last_request": req.t if req else None, "decision": dec[-1] if dec else None,
                           "power_control": (full.get(u.id) or {}).get("power_control", "fan"),
                           "levels": (full.get(u.id) or {}).get("fan_modes") or []}
        zones = {}
        for z in layout.zones:
            zm = (cfg.mapping.get("zones") or {}).get(z.id) or {}
            last = p.last_reading(zm.get("thermometer"), now) if not np.isfinite(p.live(zm.get("thermometer"))) else None
            zones[z.id] = {"name": z.name, "temperature": p.live(zm.get("thermometer")), "last_reading": last,
                           "windows_open": [w for w in zm.get("windows", []) or [] if (s.collector.states.get(w) or {}).get("state") == "on"]}
        return _json({
            "ha": {"connected": s.ha.connected.is_set(), "error": s.ha.error, "version": s.ha.version, "url": s.ha.url},
            "shadow": cfg.shadow, "plan": {"created": p.state.created or None, "error": p.state.error,
                                           "running": ({**p.planning, "seconds": round(now / 1000 - p.planning["since"] / 1000, 1)}
                                                       if p.planning else None),
                                           "waiting": p.waiting,
                                           "time_limit_s": cfg.settings_obj().time_limit_s,
                                           "took_s": (p.state.info or {}).get("plan_seconds"),
                                           "steps": (p.state.info or {}).get("steps"),  # [all, on/off] of the last plan
                                           "mode": p.state.plan.mode if p.state.plan else None,
                                           "cost": p.state.plan.cost if p.state.plan else None},
            "model": {"trained": p.params is not None, "finished": (p.report or {}).get("finished"),
                      "training": s.trainer.running, "progress": s.trainer.progress(), "error": s.trainer.error},
            "backfill": s.collector.backfill_status, "units": units, "zones": zones,
            "outdoor": p.live(cfg.mapping.get("outdoor")), "uptime_s": time.time() - s.started, "tz": str(p.tz()),
            "build": BUILD, "overrides": overrides_shown(p, now), "correction": p.correction(), "away": p.away(),
            "plan_lead_s": round(p.plan_lead(), 0),
        })

    # ---- overrides: a room to a temperature, a unit to run a while ----
    @app.get("/api/overrides", dependencies=[Depends(auth)])
    async def overrides():
        return _json(svc().planner.overrides.list())

    @app.post("/api/overrides", dependencies=[Depends(auth)])
    async def add_override(body: dict):
        """{zone, target, at?, hold_min?, until?}: the room at target °C, now or by 'at',
        held hold_min after or until 'until'. {unit, run_min, toggle?}: the unit runs
        that long whatever the temperature; with toggle, a run going on is ended instead.
        Either with max_level: no higher fan level meanwhile (0 the quietest, or the level's
        name, "low" or "+2 K"). Rooms and units by id, name, German name, alias, or one of
        their entities."""
        from .overrides import find_unit, find_zone, parse_time
        s = svc()
        p = s.planner
        cfg = s.cfgs.config
        layout = cfg.layout_obj()
        now = time.time() * 1000
        tz = p.tz()
        try:
            if body.get("unit") is not None:
                uid = find_unit(layout, cfg.mapping, body["unit"])
                if uid is None:
                    raise ValueError(f"no unit {body['unit']!r}")
                if body.get("toggle") and p.overrides.run_for(uid, now):
                    await p.cancel_override(unit=uid)
                    return {"cancelled": True, "unit": uid}
                minutes = float(body.get("run_min") or 15)
                if not 1 <= minutes <= 240:
                    raise ValueError("run_min: 1 to 240 minutes")
                o = await p.add_override("run", now, unit=uid, minutes=minutes, source=body.get("source", "api"),
                                         max_level=level_of(body.get("max_level"), [uid], layout, p.mapping()))
            else:
                zid = find_zone(layout, cfg.mapping, body.get("zone"))
                if zid is None:
                    raise ValueError(f"no room {body.get('zone')!r}")
                target = float(body["target"])
                if not 5 <= target <= 30:
                    raise ValueError("target: 5 to 30 °C")
                ready = parse_time(body.get("at"), now, tz)
                until = parse_time(body.get("until"), now, tz)
                hold = float(body.get("hold_min") or 0)
                if until is not None and until <= max(now, ready or 0):
                    raise ValueError("until must come after now and after 'at'")
                if not 0 <= hold <= 24 * 60:
                    raise ValueError("hold_min: 0 to 1440")
                o = await p.add_override("target", now, zone=zid, target=target, ready_at=ready, hold_min=hold,
                                         until=until, source=body.get("source", "api"),
                                         max_level=level_of(body.get("max_level"), [u.id for u in layout.units if u.zone == zid],
                                                            layout, p.mapping()))
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(422, str(e) if not isinstance(e, KeyError) else f"missing {e}")
        return _json(o.to_dict())

    # ---- away: every room in one comfort function until a time ----
    @app.get("/api/away", dependencies=[Depends(auth)])
    async def get_away():
        return _json({"away": svc().planner.away()})

    @app.post("/api/away", dependencies=[Depends(auth)])
    async def set_away(body: dict):
        """{function?, until? | hours? | days?}: away until then (a time "18:00", an ISO date and
        time, or ms), every room in that comfort function (by id or name; frost protection by
        default, else the most relaxed). The plan heats back up in time for the return."""
        from .overrides import parse_time
        s = svc()
        p = s.planner
        cfg = s.cfgs.config
        now = time.time() * 1000
        fns = {f["id"]: f for f in cfg.functions}
        want = str(body.get("function") or "").strip().lower()
        fid = next((i for i, f in fns.items() if want and want in (i.lower(), str(f.get("name", "")).lower())), None)
        if want and fid is None:
            raise HTTPException(422, f"function: none called {body.get('function')!r} ({', '.join(fns)})")
        fid = fid or ("frost" if "frost" in fns else "relaxed" if "relaxed" in fns else next(iter(fns)))
        try:
            until = parse_time(body.get("until"), now, p.tz())
            if until is None and (body.get("hours") or body.get("days")):
                until = now + float(body.get("hours") or 0) * 3.6e6 + float(body.get("days") or 0) * 864e5
        except (TypeError, ValueError) as e:
            raise HTTPException(422, f"until: {e}")
        if until is None or until <= now:
            raise HTTPException(422, "until (or hours, days): a time to come")
        if until > now + 60 * 864e5:
            raise HTTPException(422, "until: at most 60 days ahead")
        return _json({"away": await p.set_away(fid, until)})

    @app.delete("/api/away", dependencies=[Depends(auth)])
    async def end_away():
        await svc().planner.set_away(None, None)
        return {"away": None}

    @app.delete("/api/overrides", dependencies=[Depends(auth)])
    async def cancel_overrides(zone: str | None = None, unit: str | None = None, id: str | None = None):
        from .overrides import find_unit, find_zone
        s = svc()
        cfg = s.cfgs.config
        layout = cfg.layout_obj()
        kw = {"id": id}
        if zone is not None:
            kw["zone"] = find_zone(layout, cfg.mapping, zone) or "?"
        if unit is not None:
            kw["unit"] = find_unit(layout, cfg.mapping, unit) or "?"
        gone = await s.planner.cancel_override(**kw)
        return _json({"cancelled": [o.to_dict() for o in gone]})

    @app.get("/api/plan", dependencies=[Depends(auth)])
    async def plan():
        p = svc().planner
        if p.state.plan is None:
            saved = svc().store.get("plan")
            if saved:
                return _json({**saved, "stale": True})
            return _json({"plan": None, "error": p.state.error})
        return _json({"plan": p.state.plan.to_dict(), "info": p.state.info, "created": p.state.created, "error": p.state.error})

    @app.post("/api/plan", dependencies=[Depends(auth)])
    async def replan():
        await svc().planner.replan(fresh=True)
        return await plan()

    @app.get("/api/history", dependencies=[Depends(auth)])
    async def history(hours: float = 48):
        """Worked out in a thread (a fortnight of minutes takes seconds on a small computer, and
        the proxies' commands must not wait for it), and kept a minute: switching back to a
        range just seen is at once. A new plan asks anew."""
        s = svc()
        hours = float(min(max(hours, 3), 24 * s.cfgs.config.history_days))
        key = ("history", hours, s.planner.state.created, s.cfgs.config.model_dump_json())
        body = await s.computed.get(key, lambda: history_data(s, hours), ttl=60.0)
        return Response(body, media_type="application/json")

    @app.post("/api/airing/skip", dependencies=[Depends(auth)])
    async def skip_airing(body: dict):
        """{"skip": "today"} for no more airing today, "2h" (or "90m") for not now; {"skip": ""}
        to suggest again. For a notification's actions in Home Assistant."""
        import re as _re

        s = svc()
        tz = s.planner.tz()
        now = datetime.now(tz)
        what = str(body.get("skip", "")).strip().lower()
        if what in ("", "none", "off", "undo"):
            until = None
        elif what == "today":
            until = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000
        else:
            m = _re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(h|m|min)?", what)
            if not m:
                raise HTTPException(422, 'skip: "today", "2h" or "90m"')
            n = float(m[1].replace(",", "."))
            minutes = n if m[2] in ("m", "min") else n * 60
            if not 0 < minutes <= 48 * 60:
                raise HTTPException(422, "skip: up to 48 hours")
            until = now.timestamp() * 1000 + minutes * MIN
        await s.planner.skip_airing(until)
        return {"skipped_until": int(until) if until else None}

    @app.post("/api/windows/later", dependencies=[Depends(auth)])
    async def close_later(body: dict):
        """{"minutes": 5}: the windows may stay open that much longer before the close sensor says so."""
        s = svc()
        try:
            minutes = float(body.get("minutes", 5))
        except (TypeError, ValueError):
            raise HTTPException(422, "minutes: a number")
        if not 0 < minutes <= 12 * 60:
            raise HTTPException(422, "minutes: up to 12 hours")
        until = time.time() * 1000 + minutes * MIN
        s.store.put("close_later", {"until": int(until)})
        asyncio.create_task(s.planner.replan(fresh=True))
        return {"close_not_before": int(until)}

    @app.get("/api/energy/days", dependencies=[Depends(auth)])
    async def energy(days: int = 14):
        s = svc()
        days = max(1, min(days, 60))
        # the day's first plans' expectations are in it: one kept anew asks anew
        key = ("energy_days", days, s.cfgs.config.model_dump_json(), json.dumps(s.store.get("forecasts") or {}, sort_keys=True))
        return _json(await s.computed.get(key, lambda: energy_days(s, days)))

    @app.get("/api/defrost", dependencies=[Depends(auth)])
    async def defrost(days: int = 14):
        """The outdoor unit's defrosts, as found in its phase's draw (not yet planned with)."""
        s = svc()
        days = max(1, min(days, s.cfgs.config.history_days))
        key = ("defrost", days, s.cfgs.config.model_dump_json())
        return _json(await s.computed.get(key, lambda: defrost_data(s, days), ttl=600.0))

    @app.get("/api/tariffs/compare", dependencies=[Depends(auth)])
    async def tariffs_compare(days: int = 30):
        """What the household's electricity of the last days cost, and what it would have
        cost with each tariff to compare (Settings: tariffs)."""
        s = svc()
        days = max(1, min(days, 90))
        try:
            key = ("tariffs", days, s.cfgs.config.model_dump_json())
            return _json(await s.computed.get(key, lambda: compare_tariffs(s, days)))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/config", dependencies=[Depends(auth)])
    async def get_config():
        return svc().cfgs.config.public()

    @app.put("/api/config", dependencies=[Depends(auth)])
    async def put_config(patch: dict):
        s = svc()
        old = s.cfgs.config
        try:
            new = s.cfgs.update(patch)
        except Exception as e:
            raise HTTPException(422, _config_error(e))
        await s.config_changed(old, new)
        return new.public()

    @app.get("/api/entities", dependencies=[Depends(auth)])
    async def entities():
        out = []
        for eid, st in sorted(svc().collector.states.items()):
            a = st.get("attributes") or {}
            e = {"id": eid, "name": a.get("friendly_name"), "state": st.get("state"),
                 "unit": a.get("unit_of_measurement"), "device_class": a.get("device_class")}
            if eid.startswith("climate."):
                e["fan_modes"] = a.get("fan_modes")
            out.append(e)
        return out

    @app.get("/api/model", dependencies=[Depends(auth)])
    async def model():
        s = svc()
        _, params = s.planner.model()
        return _json({"params": params.to_dict(), "trained": s.planner.params is not None, "report": s.planner.report,
                      "training": s.trainer.running, "started": s.trainer.started, "progress": s.trainer.progress(),
                      "error": s.trainer.error, "models": s.planner.models(), "kept": s.store.get("model_kept"),
                      "explore": s.planner.exploring()})

    @app.post("/api/model/explore", dependencies=[Depends(auth)])
    async def explore(body: dict):
        """Try every level for some days (default 3) so training sees them all; days 0 ends it."""
        s = svc()
        try:
            days = float(body.get("days", 3))
        except (TypeError, ValueError):
            raise HTTPException(422, "days: a number")
        if not 0 <= days <= 14:
            raise HTTPException(422, "days: 0 to 14")
        ex = s.planner.explore(days)
        asyncio.create_task(s.planner.replan())
        return {"explore": ex}

    @app.post("/api/model/use/{mid}", dependencies=[Depends(auth)])
    async def use_model(mid: str):
        """Plan with an earlier model again (the last ten are kept). Nightly training
        then waits until one is started by hand."""
        s = svc()
        if s.trainer.running:
            raise HTTPException(409, "training is running")
        if s.planner.use_model(mid) is None:
            raise HTTPException(404, "no such model")
        asyncio.create_task(s.planner.replan())
        return {"ok": True}

    @app.post("/api/model/train", dependencies=[Depends(auth)])
    async def train(fresh: bool = False):
        s = svc()
        if s.trainer.running:
            raise HTTPException(409, "training is running")
        asyncio.create_task(s.trainer.run(use_current=not fresh))
        return {"started": True}

    @app.get("/api/schedule/preview", dependencies=[Depends(auth)])
    async def schedule_preview(days: int = 14, step_min: int = 30, refresh: bool = False):
        """The saved rules and the calendar's events over the coming days; refresh fetches the calendar now."""
        s = svc()
        cfg = s.cfgs.config
        tz = s.planner.tz()
        layout = cfg.layout_obj()
        days = max(1, min(days, 14))  # the calendar is fetched for two weeks
        t0 = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
        n = days * 24 * 60 // step_min
        starts = [t0 + timedelta(minutes=step_min * k) for k in range(n)]
        ends = [x + timedelta(minutes=step_min) for x in starts]
        cal = await s.planner.calendar(refresh=refresh) if s.ha.connected.is_set() or not cfg.calendar else \
            {"calendar": cfg.calendar, "events": [], "fetched": None, "error": "Home Assistant is not connected"}
        inside = [e for e in cal["events"] if e["end"] > starts[0] and e["start"] < ends[-1]]
        specs, listing = s.planner.event_specs(inside)
        res = resolve(starts, ends, layout.zone_ids, [u.id for u in layout.units], cfg.defaults, cfg.rule_objs(), specs)
        if refresh and s.ha.connected.is_set():
            asyncio.create_task(s.planner.replan(fresh=True))  # the plan sees the calendar as it is now
        return _json({"start": int(t0.timestamp() * 1000), "step_min": step_min, "function": res.function,
                      "offset": res.offset, "locked": res.locked, "source": res.source,
                      "event_zone": res.event_zone, "event_unit": res.event_unit, "no_airing": res.no_airing,
                      "max_level": res.max_level,
                      "target": {z: [None if v != v else v for v in a] for z, a in res.target.items()},
                      "calendar": {"entity": cal["calendar"], "fetched": cal["fetched"], "error": cal["error"],
                                   "events": sorted(listing, key=lambda e: e["start"])}})

    @app.get("/api/diagnostics", dependencies=[Depends(auth)])
    async def diagnostics(days: float = 30):
        from .diagnostics import collect, to_gzip
        s = svc()
        days = max(1.0, min(days, 365.0))
        blob = await asyncio.to_thread(lambda: to_gzip(collect(s.cfgs.config, s.store, s.collector.meta, days)))
        name = datetime.now(s.planner.tz()).strftime("climate-optimizer-diagnostics-%Y%m%d-%H%M.json.gz")
        return Response(blob, media_type="application/gzip", headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/import", dependencies=[Depends(auth)])
    async def import_export(request: Request):
        """Load an export (the browser snippet's, or a diagnostics file) into the store, e.g. before the first training."""
        raw = await request.body()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        try:
            export = json.loads(raw)
        except ValueError:
            raise HTTPException(422, "not a JSON export")
        s = svc()
        n = 0
        for eid, rows in (export.get("history") or {}).items():
            conv = []
            for r in rows:
                t = _to_ms(r[0])
                if t is not None:
                    conv.append([t] + list(r[1:]))
            s.store.add_rows(eid, conv)
            n += len(conv)
        for eid, rows in (export.get("stats_5min") or {}).items():
            conv = [[_to_ms(a), b] for a, b in rows if b is not None and _to_ms(a) is not None]
            s.store.add_rows(eid, conv)
            n += len(conv)
        meta = {**s.collector.meta, **(export.get("meta") or {})}
        s.collector.meta = meta
        s.store.put("meta", meta)
        return {"rows": n}

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    if WEB.exists():
        app.mount("/static", StaticFiles(directory=WEB), name="static")

        @app.get("/")
        async def index():
            return FileResponse(WEB / "index.html")

    return app


def overrides_shown(p, now: float) -> list[dict]:
    """The overrides, a room's target with until when the plan holds it (planned_until)."""
    out = []
    for o in list(p.overrides.items):
        d = o.to_dict()
        if o.kind == "target":
            end = p.overrides.plan_end(o, now, p.reach)
            d["planned_until"] = int(end) if end < now + 2 * 864e5 else None
        out.append(d)
    return out


def level_of(v, unit_ids: list[str], layout, mapping: dict) -> int | None:
    """A fan level asked for: its number (0 the quietest) or its name, as the units have it."""
    if v is None or v == "":
        return None
    acs = [u for u in layout.units if u.id in unit_ids and u.kind == "ac"]
    if not acs:
        raise ValueError("max_level: no AC unit there")
    top = max(u.levels for u in acs) - 1
    if isinstance(v, (int, float)) or str(v).strip().lstrip("-").isdigit():
        n = int(v)
    else:
        modes = [str(x).lower() for x in ((mapping.get("units") or {}).get(acs[0].id) or {}).get("fan_modes") or []]
        if str(v).strip().lower() not in modes:
            raise ValueError(f"max_level: no level {v!r}" + (f" ({', '.join(modes)})" if modes else ""))
        n = modes.index(str(v).strip().lower())
    if not 0 <= n <= top:
        raise ValueError(f"max_level: 0 to {top}")
    return n


def _to_ms(v):
    from .collector import _ms
    try:
        return _ms(v)
    except (TypeError, ValueError):
        return None


def _r(a, d=2):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(x) else round(float(x), d) for x in a]


def retrain_due(done_s: float, now: datetime, hour: int) -> bool:
    """In the retrain hour, unless trained since it began (a training by hand in the
    evening does not skip the night's: that one has the evening's data too)."""
    if now.hour != hour:
        return False
    return done_s < now.replace(minute=0, second=0, microsecond=0).timestamp()


def history_data(s, hours: float) -> bytes:
    """The History page's data over the last hours, as JSON."""
    cfg = s.cfgs.config
    p = s.planner
    hours = float(min(max(hours, 3), 24 * cfg.history_days))
    now = int(time.time() * 1000)
    start = int(now - hours * 3.6e6)
    layout, _ = p.model()
    ex = s.store.export(tracked_entities(cfg.mapping), start, now, s.collector.meta, {**p.location(), "tz": str(p.tz())})
    out: dict = {"start": start, "end": now}
    try:
        g = build_grid(parse_rows(ex), layout, p.mapping(), start=start, min_hours=1)
    except ValueError as e:
        out["error"] = str(e)
    else:
        out.update({
            "t": g.t.astype(np.int64).tolist(),
            "temp": {z: _r(g.T[:, i], 2) for i, z in enumerate(layout.zone_ids)},
            "tout": _r(g.tout, 2),
            "ghi": _r(g.ghi * 1000, 0), "cloud": _r(g.cloud * 100, 0),
            "units": {u: {"heat": _r(f[:, 0].sum(1), 2), "cool": _r(f[:, 1].sum(1), 2),
                          "level": _r((f.sum(1) * np.arange(f.shape[2])).sum(1) / np.maximum(1e-9, f.sum((1, 2))), 2)}
                      for u, f in g.ac_frac.items()},
            "heater": {u: _r(v, 3) for u, v in g.heater_kw.items()},
            "phase": _r(g.phase, 3),
            "open": {z: _r(g.open[:, j], 2) for j, z in enumerate(layout.window_zones)},
        })
        try:
            out.update(history_cop(p.model()[1], layout, g, (p.state.plan.mode if p.state.plan else "heat")))
        except Exception:  # the charts do without it
            log.exception("COP for the history")
    ph = s.store.get("price_history") or {}
    out["prices"] = [[int(k), v[0], v[1]] for k, v in sorted(ph.items(), key=lambda x: int(x[0])) if int(k) >= start - 3.6e6]
    # what the plans predicted an hour ahead, against what came
    pred: dict = {}
    took: list = []  # how long each plan took: [t, seconds, solver limit, [[what, s, status], ...], failed, [steps, on/off]]
    for rec in s.store.plans(start - 3_600_000, now):
        if rec["t"] >= start and isinstance(rec.get("seconds"), (int, float)):
            took.append([rec["t"], rec["seconds"], rec.get("limit"), rec.get("solves") or [], rec.get("failed"), rec.get("steps")])
        times = rec.get("times")
        if not isinstance(times, list) or len(times) < 2:
            continue
        k = int(np.searchsorted(times, times[0] + 3_600_000))
        if k >= len(times):
            continue
        for z, a in (rec.get("temp") or {}).items():
            pred.setdefault(z, []).append([times[k], a[k]])
    out["predicted_1h"] = pred
    out["plan_took"] = took
    # defrosts, to mark in the charts: [start, end, "run" | "stop"]; found from half an hour before (a run's draw before it)
    try:
        ev, _ = find_defrosts(s, start - 30 * MIN, now)
        out["defrosts"] = [[e["start"], e["end"], e["kind"]] for e in ev or [] if e["end"] > start]
    except Exception:  # the charts do without them
        log.exception("defrosts for the history")
        out["defrosts"] = []
    return _json(out).body


def history_cop(params, layout, g, mode: str = "heat") -> dict:
    """The outdoor unit's COP as the model has it, at each recorded step the AC units ran (their heat
    at the levels they ran, over what that draws, its base and its loss at high load included; the current model's
    efficiency, not a measurement), and at a middling heat throughout for comparison."""
    from .model.thermal import level_heat, outdoor_unit
    acs = [u for u in layout.units if u.kind == "ac" and u.id in g.ac_frac and u.id in params.units]
    out: dict = {}
    if not acs:
        return out
    K = len(g.t)
    tout = np.asarray(g.tout, float)
    t_ok = np.where(np.isfinite(tout), tout, 5.0)
    q = np.zeros((K, len(acs)))
    tin = np.full((K, len(acs)), 21.0)
    share = np.zeros(K)
    for j, u in enumerate(acs):
        f = g.ac_frac[u.id]  # (K, heat | cool, level)
        L = f.shape[2]
        for lv in range(L):
            q[:, j] += f[:, 0, lv] * level_heat(params, u.id, np.full(K, lv), 1, t_ok)
            q[:, j] += f[:, 1, lv] * level_heat(params, u.id, np.full(K, lv), 2, t_ok)
        share = np.maximum(share, f.sum(axis=(1, 2)))
        zi = layout.zone_index(u.zone)
        tin[:, j] = np.where(np.isfinite(g.T[:, zi]), g.T[:, zi], 21.0)
    qd, P = outdoor_unit(params, q, tin, t_ok, share)
    Q = np.abs(qd).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cop = np.where((Q > 0.05) & (P > 1e-6) & np.isfinite(tout), Q / P, np.nan)
    qref = mpc.reference_heat(params)
    out["cop"] = _r(cop, 2)
    out["cop_ref"] = {"kw": qref, "cop": _r(mpc.reference_cop(params, mode, tout, qref), 2)}
    return out


def _config_error(e: Exception) -> str:
    """What was wrong with a config, without the validator's wrapping."""
    from pydantic import ValidationError
    if not isinstance(e, ValidationError):
        return str(e)
    return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg'].removeprefix('Value error, ')}" if x["loc"] else
                     x["msg"].removeprefix("Value error, ") for x in e.errors())


def _minute_steps(store, eid: str | None, t: np.ndarray, end: int, scale: float = 1.0, fresh_min: float = 5) -> np.ndarray:
    """A numeric sensor's minute means at the minute starts t, the last one before each if it is at
    most fresh_min old; NaN where none."""
    out = np.full(len(t), np.nan)
    if eid and len(t) and (s := store.series(eid, int(t[0]), int(end))) is not None:
        st, sv = s
        i = np.searchsorted(st, t, side="right") - 1
        ok = (i >= 0) & (t - st[np.clip(i, 0, None)] < fresh_min * MIN)
        out[ok] = sv[i[ok]] * scale
    return out


def defrost_minutes(store, mapping: dict, meta: dict, layout, start: int, end: int) -> dict:
    """One-minute steps from start to end: "t" minute starts (ms), "kw" the outdoor unit's phase less
    the plugs measured on it, "run" some AC unit heating (its proxy says so), "tout" the outside
    temperature (the weather's: no sun on it), "unit_t" the outdoor unit's thermometer (NaN without)."""
    from .model.dataset import ENERGY_UNITS, _unit_w, is_counter
    t = np.arange(int(start // MIN * MIN), int(end), MIN, dtype=float)
    ph = mapping.get("phase")
    if ph and is_counter(meta, ph):  # a meter: what it counted each minute, as power
        r = _minute_steps(store, ph, np.append(t, t[-1] + MIN) if len(t) else t, end + MIN,
                          ENERGY_UNITS.get(str((meta.get(ph) or {}).get("unit") or "").lower(), 1.0))
        kw = np.diff(r) * 60.0 if len(t) else r
        kw[kw < 0] = np.nan  # the meter was reset
    else:
        kw = _minute_steps(store, ph, t, end, _unit_w(meta, ph) if ph else 1.0)
    for e in mapping.get("phase_subtract") or []:  # a computer on a plug: not the outdoor unit
        if e and e != ph:
            kw = kw - np.nan_to_num(_minute_steps(store, e, t, end, _unit_w(meta, e)))
    run = ac_running(store, mapping, layout, t, ("heating", "preheating", "defrosting")) if len(t) else np.zeros(0, bool)
    tout = np.full(len(t), np.nan)
    w = mapping.get("weather")
    if w and len(t) and (rows := store.rows(w, int(t[0]), int(end))):
        wt = np.array([float(r[0]) for r in rows])
        wv = np.array([float(r[2]) if len(r) > 2 and isinstance(r[2], (int, float)) else np.nan for r in rows])
        i = np.searchsorted(wt, t, side="right") - 1
        tout = np.where(i >= 0, wv[np.clip(i, 0, None)], np.nan)
    # whole degrees, written once a minute while it reads the same: a quarter of an hour old is still now
    unit_t = _minute_steps(store, mapping.get("outdoor_unit"), t, end, fresh_min=15)
    return {"t": t, "kw": kw, "run": run, "tout": tout, "unit_t": unit_t}


def find_defrosts(s, start: int, end: int):
    """Defrosts from start to end, in runs and right after a stop (model/defrost.py), with the minutes
    they were found in (defrost_minutes); None for the events where no phase was recorded."""
    from .model.defrost import detect, detect_after_stop
    p = s.planner
    layout, _ = p.model()
    m = defrost_minutes(s.store, p.mapping(), s.collector.meta, layout, int(start), int(end))
    if not np.isfinite(m["kw"]).any():
        return None, m
    st = s.cfgs.config.settings_obj()
    t, kw, run, tout = m["t"], m["kw"], m["run"], m["tout"]
    ev = detect(t, kw, run, tout, m["unit_t"], drop=st.defrost_drop, max_len=int(st.defrost_max_min), min_pre_kw=st.defrost_min_kw,
                min_dip_kw=st.defrost_dip_kw, warm=st.defrost_warm_k)
    ev = sorted(ev + detect_after_stop(t, kw, run, tout, events=ev, min_pre_kw=st.defrost_min_kw), key=lambda e: e["start"])
    return ev, m


def defrost_data(s, days: int) -> dict:
    """Defrosts found over the last days, and how often by outside temperature."""
    from .model.defrost import summary
    end = time.time() * 1000
    ev, m = find_defrosts(s, int(end - days * 864e5), int(end))
    run, tout = m["run"], m["tout"]
    if ev is None:
        return {"days": days, "events": [], "bands": [], "error": "no phase recorded: set the outdoor unit's phase in Settings"}
    return {"days": days, "events": ev[-60:], "count": len(ev), "after_stop": sum(e["kind"] == "stop" for e in ev),
            "running_h": round(float(run.sum()) / 60, 1), "bands": summary(ev, run, tout)}


def compare_tariffs(s, days: int) -> dict:
    """The household's use over the last days (every phase measured), at the prices paid
    then, and at each tariff to compare, with the monthly fees for the days covered."""
    from .inputs import tariff_price_at

    cfg = s.cfgs.config
    p = s.planner
    tz = p.tz()
    m = p.mapping()
    end = time.time() * 1000
    start = end - days * 864e5
    # only the phases: read and reckoned on their own, not with the rooms and units (a month of minutes)
    phase = m.get("phase") or ""
    others = [e for e in m.get("phases_other") or [] if e and e != phase]
    step = 5 * 60_000
    t0 = math.ceil(start / step) * step
    K = max(0, int((end - t0) // step))
    t = t0 + step * np.arange(K, dtype=float)
    dt_h = step / 3.6e6
    parsed = parse_rows(s.store.export([e for e in [phase, *others] if e], int(start - 3.6e6), int(end), s.collector.meta, None))
    base = power_kw(parsed, phase, t0, step, K)
    if not np.isfinite(base).any():
        raise ValueError("no phase recorded: set the phase with the outdoor unit (and the other phases) in Settings")
    house = base + (np.sum([power_kw(parsed, e, t0, step, K) for e in others], axis=0) if others else 0.0)
    ph = s.store.get("price_history") or {}
    prices = sorted((int(k), v[0], v[1]) for k, v in ph.items())
    starts = [a for a, _, _ in prices]

    def paid_at(t):
        i = bisect.bisect_right(starts, t) - 1
        return prices[i][2] if i >= 0 and prices[i][0] <= t < prices[i][1] else math.nan

    paid = np.array([paid_at(x + 1) for x in t])
    ok = np.isfinite(house) & np.isfinite(paid)  # the same steps for every tariff
    if not ok.any():
        raise ValueError("no time with every phase and the price recorded yet")
    kwh = np.clip(house[ok], 0.0, None) * dt_h
    local = [datetime.fromtimestamp(x / 1000, tz) for x in t[ok]]
    covered = ok.sum() * dt_h / 24.0
    month = 365.25 / 12
    total = float(kwh.sum())
    night = np.array([d.hour >= 22 or d.hour < 6 for d in local])

    def row(name, energy, fee, current=False):
        tot = energy + fee
        return {"name": name, "current": current, "energy_eur": round(energy, 2), "fee_eur": round(fee, 2),
                "total_eur": round(tot, 2), "ct_per_kwh": round(100 * tot / total, 2) if total > 0 else None,
                "month_eur": round(tot / covered * month, 2)}

    rows = [row("Now (" + {"tibber_prices": "Tibber", "attributes": "dynamic", "fixed": "fixed"}.get(cfg.prices.source, "now") + ")",
                float(np.dot(kwh, paid[ok])), cfg.prices.monthly_fee * covered / month, True)]
    for tf in cfg.tariffs:
        pr = np.array([tariff_price_at(tf.price, tf.periods, d) for d in local])
        rows.append(row(tf.name, float(np.dot(kwh, pr)), tf.monthly_fee * covered / month))
    for r in rows:
        r["diff_month_eur"] = round(r["month_eur"] - rows[0]["month_eur"], 2)
    unit_phase = float(np.nansum(np.clip(base[ok], 0.0, None)) * dt_h)
    return {"days": round(covered, 1), "asked_days": days, "coverage": round(float(ok.sum() / max(1, K)), 3),
            "kwh": round(total, 1), "kwh_per_day": round(total / covered, 1), "night_share": round(float(kwh[night].sum() / total), 3) if total else None,
            "outdoor_phase_kwh": round(unit_phase, 1), "phases": 1 + len(others), "tariffs": rows}


def energy_days(s, days: int) -> list[dict]:
    """Per day: the units' electricity as the day's first plan expected it, and as
    measured (the outdoor unit's phase, less what it draws with every unit off, plus
    the heaters' plugs), hour by hour."""
    cfg = s.cfgs.config
    p = s.planner
    tz = p.tz()
    layout, _ = p.model()
    now = datetime.now(tz)
    day0 = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    start, end = int(day0.timestamp() * 1000), int(now.timestamp() * 1000)
    fc = s.store.get("forecasts") or {}
    ph = s.store.get("price_history") or {}
    prices = sorted((int(k), v[0], v[1]) for k, v in ph.items())
    # measured, from the 5-minute grid; other loads on the phase from all-off times, by hour of day
    meas, other_h = {}, {}
    p_starts = [a for a, _, _ in prices]

    def price_at(t):
        i = bisect.bisect_right(p_starts, t) - 1
        return prices[i][2] if i >= 0 and prices[i][0] <= t < prices[i][1] else None

    def hour_price(h):
        """The hour's mean price (quarter-hour prices differ within it)."""
        ps = [x for q in range(4) if (x := price_at(h + q * 900_000 + 1)) is not None]
        return sum(ps) / len(ps) if ps else None

    try:
        ex = s.store.export(tracked_entities(cfg.mapping), int(start - 7 * 864e5), end, s.collector.meta, {**p.location(), "tz": str(tz)})
        g = build_grid(parse_rows(ex), layout, p.mapping(), min_hours=1)
    except ValueError:
        g = None
    if g is not None:
        ac = [u.id for u in layout.ac_units]
        anyon = np.max([g.unit_running(u) for u in ac], axis=0) if ac else np.zeros(g.K)
        heat = sum(g.heater_kw.values()) if g.heater_kw else np.zeros(g.K)
        hod = np.array([datetime.fromtimestamp(t / 1000, tz).hour for t in g.t])
        off = (anyon < 0.01) & np.isfinite(g.phase)
        overall = float(np.nanmean(g.phase[off])) if off.any() else 0.0
        prof = np.array([float(np.nanmean(g.phase[off & (hod == h)])) if (off & (hod == h)).sum() >= 12 else overall for h in range(24)])
        for k in range(g.K):
            if g.t[k] < start or not np.isfinite(g.phase[k]):
                continue
            a = datetime.fromtimestamp(g.t[k] / 1000, tz)
            h = int(a.replace(minute=0, second=0, microsecond=0).timestamp() * 1000)
            m = meas.setdefault(h, [0.0, 0.0, 0.0, 0, 0.0, 0.0])  # phase, heaters, other loads (kWh), steps, € and kWh priced
            m[0] += float(g.phase[k]) * g.dt_h
            m[1] += float(np.nan_to_num(heat[k])) * g.dt_h
            m[2] += prof[hod[k]] * g.dt_h
            m[3] += 1
            pk = price_at(g.t[k])
            if pk is not None:  # each step at its own price
                w = max(0.0, float(g.phase[k]) - prof[hod[k]] + float(np.nan_to_num(heat[k]))) * g.dt_h
                m[4] += w * pk
                m[5] += w
        other_h = {h: v[2] for h, v in meas.items()}

    out = []
    for i in range(days):
        d = (day0 + timedelta(days=i)).date()
        f = fc.get(d.isoformat())
        rows = []
        midnight = datetime.combine(d, datetime.min.time(), tz).timestamp()
        for hh in range(25):  # 23 to 25 hours, as the clocks go
            t = datetime.fromtimestamp(midnight + hh * 3600, tz)
            if t.date() != d:
                break
            h = int(t.timestamp() * 1000)
            m = meas.get(h)
            whole = m is not None and m[3] >= 0.8 * 3600 / (g.dt_h * 3600) and h + 3_600_000 <= end  # a finished, recorded hour
            units = max(0.0, m[0] - m[2]) + m[1] if whole else None
            planned = (f or {}).get("hours", {}).get(str(h))
            hp = hour_price(h)
            paid = m[4] / m[5] if whole and m[5] > 1e-9 else hp  # what the hour's use paid on average
            rows.append([h, planned, None if units is None else round(units, 4), hp, paid])
        covered = [r for r in rows if r[1] is not None and r[2] is not None]
        measured = [r for r in rows if r[2] is not None]
        out.append({
            "date": d.isoformat(), "start": rows[0][0] if rows else None,
            "forecast_made": (f or {}).get("made"),
            "planned_kwh": round(sum(r[1] for r in covered), 3) if covered else None,  # the hours both have
            "measured_kwh": round(sum(r[2] for r in covered), 3) if covered else None,
            "planned_day_kwh": round(sum((f or {}).get("hours", {}).values()), 3) if f else None,
            "measured_day_kwh": round(sum(r[2] for r in measured), 3) if measured else None,
            "measured_hours": len(measured), "compared_hours": len(covered),
            "planned_eur": round(sum(r[1] * r[3] for r in covered if r[3] is not None), 3) if covered else None,
            "measured_eur": round(sum(r[2] * r[4] for r in measured if r[4] is not None), 3) if measured else None,
            "other_kwh": round(sum(other_h.get(r[0], 0.0) for r in rows), 3),
            "hours": rows,
        })
    return out


def _json(obj):
    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return conv(x.tolist())
        if isinstance(x, (np.floating, float)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x
    return JSONResponse(conv(obj))
