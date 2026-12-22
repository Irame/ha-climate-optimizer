"""The service end to end against the simulated apartment."""

import json
import time
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from climate_optimizer.app import create_app
from climate_optimizer.demo import demo_service
from climate_optimizer.model.layout import Params, default_layout, default_params


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    svc = demo_service(tmp_path_factory.mktemp("data"))
    # skip the first training: the defaults are good enough to plan with
    p = default_params(default_layout())
    svc.store.put("params", p.to_dict())
    svc.planner.params = p
    with TestClient(create_app(service=svc)) as c:
        c.svc = svc
        yield c


def test_status_and_plan(client):
    st = client.get("/api/status").json()
    assert st["ha"]["connected"]
    assert set(st["units"]) == {"office", "bedroom", "living", "bath"}
    r = client.post("/api/plan").json()
    plan = r["plan"]
    assert plan["mode"] in ("heat", "cool")
    assert len(plan["t"]) == len(plan["price"]) + 1
    assert set(plan["temp"]) == {"office", "bedroom", "living", "bath", "hall"}
    assert r["info"]["units"]["office"]["proxy"] == "climate.office_proxy"


def test_command_answers_the_proxy(client):
    client.post("/api/plan")
    body = client.svc.ha.world.request("living")
    a = client.post("/api/v1/command", json=body).json()
    assert a.get("hvac_mode") in ("heat", "cool", "off")
    assert "valid_until" in a and a["reason"]
    if a["hvac_mode"] != "off":
        assert 0 <= a["fan_level"] <= 3
    unknown = client.post("/api/v1/command", json={"entity_id": "climate.nobody"}).json()
    assert unknown["follow"] is False


def test_shadow_mode_defers(client):
    client.put("/api/config", json={"shadow": True})
    client.post("/api/plan")
    a = client.post("/api/v1/command", json=client.svc.ha.world.request("office")).json()
    assert a["follow"] is False and a["reason"].startswith("shadow")
    client.put("/api/config", json={"shadow": False})


def test_config_validation_and_secrets(client):
    r = client.put("/api/config", json={"rules": [{"id": "x", "name": "x", "action": "comfort", "function": "nope"}]})
    assert r.status_code == 422
    lay = client.get("/api/config").json()["layout"]
    lay["zones"][0]["height_m"] = 40
    r = client.put("/api/config", json={"layout": lay})
    assert r.status_code == 422 and r.json()["detail"].startswith("layout: office: height_m is 40")  # said plainly
    client.put("/api/config", json={"ha": {"token": "secret"}})
    assert client.get("/api/config").json()["ha"]["token"] == "********"
    client.put("/api/config", json={"ha": {"token": "********"}})  # masked value keeps the stored one
    assert client.svc.cfgs.config.ha.token == "secret"


def test_api_token(client):
    client.put("/api/config", json={"api_token": "tok"})
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"Authorization": "Bearer tok"}).status_code == 200
    client.put("/api/config", json={"api_token": ""}, headers={"Authorization": "Bearer tok"})
    assert client.get("/api/status").status_code == 200


def test_schedule_preview_and_history(client):
    pv = client.get("/api/schedule/preview?days=7").json()
    assert len(pv["function"]["living"]) == 7 * 48
    assert "relaxed" in pv["function"]["living"]
    h = client.get("/api/history?hours=24").json()
    assert "error" not in h, h.get("error")
    assert len(h["t"]) > 200 and set(h["temp"]) >= {"office", "living"}
    assert h["prices"]
    # the units' part of the phase: never more than the phase, nothing where it is not known
    ac, ph = h["units_kw"], h["phase"]
    assert len(ac) == len(ph) and all((a is None) == (p is None) and (a is None or a <= p + 1e-9) for a, p in zip(ac, ph))
    assert "decisions" not in h  # a fortnight of them was most of the answer, and nothing used it
    assert client.get("/api/history?hours=24").content == client.get("/api/history?hours=24").content  # kept a minute
    r = client.get("/static/app.js")
    assert r.headers.get("content-encoding") == "gzip" and "pages" in r.text  # compressed, for a phone over a VPN


def test_history_marks_defrosts(client, monkeypatch):
    """The defrosts found in the time shown come with the history, for the charts to shade; one that
    ended before it does not, and the history does without them when finding them fails."""
    import climate_optimizer.app as appmod

    now = int(time.time() * 1000)
    ev = [{"start": now - 20 * 3_600_000, "end": now - 20 * 3_600_000 + 8 * 60_000, "kind": "run"},
          {"start": now - 3 * 3_600_000, "end": now - 3 * 3_600_000 + 8 * 60_000, "kind": "run"},
          {"start": now - 3_600_000, "end": now - 3_600_000 + 4 * 60_000, "kind": "stop"}]
    monkeypatch.setattr(appmod, "find_defrosts", lambda s, a, b: (ev, None))
    h = client.get("/api/history?hours=7").json()
    assert h["defrosts"] == [[e["start"], e["end"], e["kind"]] for e in ev[1:]]

    def fails(s, a, b):
        raise RuntimeError("no minutes")
    monkeypatch.setattr(appmod, "find_defrosts", fails)
    h = client.get("/api/history?hours=8").json()
    assert h["defrosts"] == [] and len(h["t"]) > 50


def test_history_and_plan_carry_the_cop(client):
    """The outdoor unit's COP as the model has it: in the history where the AC units ran, in the plan
    where they are to run; and at one heat throughout for comparison, the same on both."""
    client.post("/api/plan")
    h = client.get("/api/history?hours=24").json()
    assert len(h["cop"]) == len(h["t"]) and len(h["cop_ref"]["cop"]) == len(h["t"])
    ran = [i for i, u in enumerate(zip(*[v["heat"] for v in h["units"].values()])) if sum(x or 0 for x in u) > 0.05]
    assert ran and all(h["cop"][i] is not None and 0.5 < h["cop"][i] < 8 for i in ran)
    d = client.get("/api/plan").json()
    assert d["info"]["cop_ref"]["kw"] == h["cop_ref"]["kw"] > 0
    assert len(d["plan"]["cop"]) == len(d["plan"]["t"]) - 1


def test_humidity_kept_and_the_frost_foretold(client):
    """The weather's humidity is kept with its rows and read from its forecast; the plan carries the
    frost on the outdoor unit now and as it grows, the history the frost as it was, and the Model
    page the frost model."""
    from climate_optimizer.collector import row_for
    from climate_optimizer.inputs import parse_forecast

    assert row_for("weather.x", 5, "rainy", {"temperature": 3.0, "cloud_coverage": 90, "humidity": 93})[4] == 93
    fc = parse_forecast([{"datetime": "2026-12-11T10:00:00+00:00", "temperature": 2.0, "humidity": 90},
                         {"datetime": "2026-12-11T11:00:00+00:00", "temperature": 2.5}])
    assert fc["rh"][0] == pytest.approx(0.9) and np.isnan(fc["rh"][1])
    client.post("/api/plan")
    d = client.get("/api/plan").json()
    fr = d["info"]["frost"]
    if d["plan"]["mode"] == "heat":
        assert len(fr["level"]) == len(d["plan"]["t"]) and 0 <= fr["now"] and fr["t"] == d["plan"]["t"]
        assert all(b > a for a, b in fr["defrosts"])
    h = client.get("/api/history?hours=12").json()
    assert len(h["frost"]["t"]) == len(h["frost"]["level"]) > 100
    df = client.get("/api/defrost?days=3").json()["frost"]
    assert {"coil_dk", "rate", "melt", "every", "rh", "fitted"} <= set(df)


def test_history_shows_how_long_plans_took(client):
    client.post("/api/plan")
    took = client.get("/api/history?hours=24").json()["plan_took"]
    t, secs, limit, solves, failed, steps = took[-1]
    assert secs >= 0 and limit > 0 and failed is None
    assert steps[0] > steps[1] >= 1  # every step, those of them on/off
    assert client.get("/api/status").json()["plan"]["steps"] == steps
    assert solves and all(len(x) == 4 and x[1] >= 0 for x in solves)  # what for, seconds, status, how it started
    assert {x[0] for x in solves} & {"heat", "cool"}


def test_ui_is_served(client):
    assert "Climate optimizer" in client.get("/").text
    r = client.get("/static/app.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/healthz").headers


def test_installable_as_an_app(client):
    client.put("/api/config", json={"api_token": "secret"})
    try:
        page = client.get("/").text
        assert 'rel="manifest" href="manifest.webmanifest"' in page
        r = client.get("/manifest.webmanifest")  # no token: the phone fetches it without one
        assert r.status_code == 200 and r.headers["content-type"].startswith("application/manifest+json")
        m = r.json()
        assert m["display"] == "standalone" and m["start_url"] == "./"
        # Chrome on Android paints the navigation bar of the installed app from these, whatever the
        # page says: the dark page, so that the bar is not white under it in dark mode
        assert m["background_color"] == m["theme_color"] == "#0d0d0d"
        sizes = {i["sizes"] for i in m["icons"] if i["type"] == "image/png"}
        assert {"192x192", "512x512"} <= sizes and any(i["purpose"] == "maskable" for i in m["icons"])
        for i in m["icons"]:
            assert client.get("/" + i["src"]).status_code == 200, i["src"]
        sw = client.get("/sw.js")
        assert sw.status_code == 200 and "javascript" in sw.headers["content-type"] and "/api/" in sw.text
        assert client.get("/static/apple-touch-icon.png").status_code == 200
    finally:
        client.put("/api/config", json={"api_token": ""}, headers={"Authorization": "Bearer secret"})


def test_fan_modes_come_from_the_proxy(client):
    svc = client.svc
    old = svc.cfgs.config.mapping
    m = {**old, "units": {u: {k: v for k, v in d.items() if k != "fan_modes"} for u, d in old["units"].items()}}
    client.put("/api/config", json={"mapping": m})
    body = {**svc.ha.world.request("office"), "source_fan_modes": ["silent", "low", "high", "turbo"]}
    client.post("/api/v1/command", json=body)
    assert svc.planner.mapping()["units"]["office"]["fan_modes"] == ["silent", "low", "high", "turbo"]
    client.put("/api/config", json={"mapping": old})


def test_diagnostics_roundtrip(client, tmp_path):
    import gzip
    import json

    from climate_optimizer.model.dataset import build_grid, parse_rows

    client.put("/api/config", json={"ha": {"token": "secret"}, "api_token": ""})
    r = client.get("/api/diagnostics?days=3")
    assert r.status_code == 200 and r.headers["content-type"] == "application/gzip"
    d = json.loads(gzip.decompress(r.content))
    assert d["kind"] == "climate-optimizer diagnostics"
    assert "secret" not in json.dumps(d)
    assert d["config"]["ha"]["token"] == "" and d["params"]
    # it is an export: it builds the training grid as it is, and loads back in
    svc = client.svc
    g = build_grid(parse_rows(d), svc.cfgs.config.layout_obj(), d["config"]["mapping"], min_hours=24)
    assert g.K > 500 and g.valid.mean() > 0.9
    n = client.post("/api/import", content=r.content).json()["rows"]
    assert n > 1000


def test_diagnostics_cli(client, tmp_path, monkeypatch):
    import gzip
    import json
    import sys

    from climate_optimizer import diagnostics

    out = tmp_path / "d.json.gz"
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(client.svc.store_path.parent), "--days", "2", "--out", str(out)])
    monkeypatch.setattr(diagnostics.os, "geteuid", lambda: 1000)
    diagnostics.main()
    d = json.loads(gzip.decompress(out.read_bytes()))
    assert d["stats_5min"] and d["history"]


def test_training_progress(client, tmp_path):
    from climate_optimizer.trainer import write_progress

    t = client.svc.trainer
    write_progress(t.progress_path, {"stage": "fit", "evaluations": 50, "budget": 200})
    assert t.progress() is None  # nothing running
    t.running, t.started = True, 0.0
    try:
        p = client.get("/api/model").json()["progress"]
        assert p["stage"] == "fit" and p["evaluations"] == 50 and p["budget"] == 200
    finally:
        t.running = False


def test_a_room_whose_units_are_off_costs_no_comfort(client):
    """Pricing it would only have the plan heat the neighbours to warm it."""
    svc = client.svc
    world = svc.ha.world
    world.units["bath"]["proxy_mode"] = "off"
    try:
        for s in world.states():  # let the collector see it
            svc.collector.states[s["entity_id"]] = s
        r = client.post("/api/plan").json()
        assert "bath" not in r["plan"]["comfort"]
        assert r["info"]["no_comfort"] == {"bath": "proxy is off"}
        assert set(r["plan"]["comfort_cost"]) <= {"office", "bedroom", "living"}
    finally:
        world.units["bath"]["proxy_mode"] = "auto"
        for s in world.states():
            svc.collector.states[s["entity_id"]] = s


def test_environment_wins_over_saved_settings(tmp_path, monkeypatch):
    from climate_optimizer.config import ConfigStore

    cs = ConfigStore(tmp_path / "config.json")
    cs.update({"ha": {"url": "http://saved:8123", "token": "saved"}})
    monkeypatch.setenv("HA_URL", "http://host.docker.internal:8123")
    cs = ConfigStore(tmp_path / "config.json")
    assert cs.config.ha.url == "http://host.docker.internal:8123" and cs.config.ha.token == "saved"
    cs.update({"ha": {"url": "http://ui:8123"}})  # the UI cannot override it
    assert cs.config.ha.url == "http://host.docker.internal:8123"
    assert cs.config.public()["env"] == {"ha_url": True, "ha_token": False}


def test_shadow_mode_plans_units_and_comfort_as_set(client):
    """Watching beside another automation: plan a unit whose proxy is off, with our own comfort temperature."""
    svc = client.svc
    world = svc.ha.world
    world.units["bath"]["proxy_mode"] = "off"
    for s in world.states():
        svc.collector.states[s["entity_id"]] = s
    try:
        client.put("/api/config", json={"shadow": True, "shadow_units": ["bath"], "shadow_comfort": {"bath": 21.5, "living": 19.0}})
        r = client.post("/api/plan").json()
        assert r["plan"]["comfort"]["bath"][0] == 21.5
        assert r["plan"]["comfort"]["living"][-1] == 19.0  # the living room's proxy says 21.5
        assert r["info"]["units"]["bath"]["anyway"] and r["info"]["units"]["bath"]["note"] is None
        assert "no_comfort" not in r["info"]
        # outside shadow mode the proxies decide again
        client.put("/api/config", json={"shadow": False})
        r = client.post("/api/plan").json()
        assert "bath" not in r["plan"]["comfort"] and r["plan"]["comfort"]["living"][-1] == 21.5
    finally:
        client.put("/api/config", json={"shadow": False, "shadow_units": [], "shadow_comfort": {}})
        world.units["bath"]["proxy_mode"] = "auto"
        for s in world.states():
            svc.collector.states[s["entity_id"]] = s


def test_preview_shows_the_calendar(client):
    svc = client.svc
    client.put("/api/config", json={"calendar": "calendar.klima"})
    pv = client.get("/api/schedule/preview?days=7&refresh=true").json()
    cal = pv["calendar"]
    assert cal["entity"] == "calendar.klima" and cal["error"] is None and cal["fetched"]
    by = {e["summary"]: e for e in cal["events"]}
    assert by["Wohnzimmer: Strict"]["understood"] and by["Wohnzimmer: Strict"]["effect"] == "Strict in Living room & kitchen"
    assert by["Schlafzimmer: aus"]["effect"] == "off: Bedroom"
    assert not by["Zahnarzt"]["understood"]
    # tomorrow 18:00-23:00 the living room is strict, from the calendar
    k = (24 + 19) * 2
    assert pv["function"]["living"][k] == "strict" and pv["event_zone"]["living"][k] and pv["source"]["living"][k] == "Wohnzimmer: Strict"
    k = (3 * 24 + 14) * 2
    assert pv["locked"]["bedroom"][k] and pv["event_unit"]["bedroom"][k]
    # without refresh the cached calendar is used
    t = cal["fetched"]
    assert client.get("/api/schedule/preview?days=7").json()["calendar"]["fetched"] == t
    client.put("/api/config", json={"calendar": ""})
    assert client.get("/api/schedule/preview?days=7").json()["calendar"]["events"] == []


def test_airing_is_planned_and_published(client):
    svc = client.svc
    world = svc.ha.world
    client.put("/api/config", json={"airing": {"enabled": True, "duration_min": 10, "per_day": 1}})
    try:
        r = client.post("/api/plan").json()
        plan, info = r["plan"], r["info"]
        assert info["airing"]["per_day"] == 1 and "done_today" in info["airing"]
        assert plan["airing"], info["airing"]
        a0, a1 = plan["airing"][0]
        assert a1 - a0 == 10 * 60_000 and a0 % (30 * 60_000) == 0
        # never at night, by the default rule, and the units in the window rooms stay off then
        tz = svc.planner.tz()
        for s, _ in plan["airing"]:
            assert 7 <= datetime.fromtimestamp(s / 1000, tz).hour < 22
        state, attrs = world.extra["sensor.climate_optimizer_airing"]
        assert datetime.fromisoformat(state).timestamp() * 1000 == a0
        assert attrs["device_class"] == "timestamp" and attrs["duration_min"] == 10
        assert set(attrs["rooms"]) == {"Office", "Bedroom", "Living room & kitchen"}
        assert info["airing"]["suggested"] == [a0, a1]
        # 'Lüften: aus' in the calendar is understood
        client.put("/api/config", json={"calendar": "calendar.klima"})
        pv = client.get("/api/schedule/preview?days=3&refresh=true").json()
        ev = next(e for e in pv["calendar"]["events"] if e["summary"] == "Lüften: aus")
        assert ev["effect"] == "no airing suggested"
        assert pv["no_airing"][(48 + 12) * 2] and pv["no_airing"][23 * 2] and not pv["no_airing"][(24 + 12) * 2]
    finally:
        client.put("/api/config", json={"airing": {"enabled": False}, "calendar": ""})
    client.post("/api/plan")
    assert world.extra["sensor.climate_optimizer_airing"][0] == "unknown"


def test_a_window_sensor_in_the_bath(client):
    """A window sensor in the bath: the layout gets its windows, the model a window that lets heat out
    (not the 0 trained before), and left out of the airing, a bath window open alone is no airing."""
    svc = client.svc
    p = svc.planner
    cfg0 = svc.cfgs.config
    old = {"layout": json.loads(json.dumps(cfg0.layout)), "mapping": json.loads(json.dumps(cfg0.mapping)),
           "airing": cfg0.airing.model_dump()}
    m = json.loads(json.dumps(cfg0.mapping))
    m.setdefault("zones", {}).setdefault("bath", {})["windows"] = ["binary_sensor.test_bath_window"]
    try:
        r = client.put("/api/config", json={"mapping": m, "airing": {**old["airing"], "enabled": True, "not_aired": ["bath"]}})
        assert r.status_code == 200, r.text
        lay = svc.cfgs.config.layout_obj()
        assert "bath" in lay.window_zones
        assert client.get("/api/config").json()["airing"]["not_aired"] == ["bath"]
        assert p.aired_zones(lay) == [z for z in lay.window_zones if z != "bath"]
        trained = Params.from_dict(json.loads(json.dumps(p.params.to_dict())))
        trained.zones["bath"]["Hw"] = 0.0  # as trained without the window
        p.params, keep = trained, p.params
        try:
            _, params = p.model()
            assert params.zones["bath"]["Hw"] > 0.05
        finally:
            p.params = keep
        # the bath window open half an hour alone: no airing
        tz = p.tz()
        now = datetime.now(tz)
        t0 = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
        nowms = now.timestamp() * 1000
        if nowms - t0 > 40 * 60_000:
            svc.store.add_rows("binary_sensor.test_bath_window", [[t0 + 60_000, "on"], [t0 + 31 * 60_000, "off"]])
            assert p.airing_done_today(nowms, tz)[0] == 0
    finally:
        client.put("/api/config", json=old)


def test_airing_done_today_counts_the_windows(client):
    from climate_optimizer.config import AiringConfig

    svc = client.svc
    p = svc.planner
    tz = p.tz()
    now = datetime.now(tz)
    if now.hour < 2:
        pytest.skip("needs a couple of hours of today")
    t0 = int(now.replace(hour=0, minute=30, second=0, microsecond=0).timestamp() * 1000)
    M = 60_000
    cfg = p.cfg
    old = {z: cfg.mapping["zones"][z].get("windows") for z in ("office", "bedroom", "living")}
    for z in old:
        cfg.mapping["zones"][z]["windows"] = [f"binary_sensor.test_window_{z}"]
    rows = {
        # 0:30-0:42 office and bedroom open: two of three rooms, an airing
        "office": [[t0, "on"], [t0 + 12 * M, "off"],
                   # 1:00-1:30 the office alone: a tilted window, not one
                   [t0 + 30 * M, "on"], [t0 + 60 * M, "off"]],
        "bedroom": [[t0 + 2 * M, "on"], [t0 + 10 * M, "off"]],
        "living": [[t0 - 3600 * 1000, "off"]],
    }
    for z, r in rows.items():
        svc.store.add_rows(f"binary_sensor.test_window_{z}", r)
    old_air = cfg.airing
    cfg.airing = AiringConfig(enabled=True, duration_min=10)
    try:
        done, last = p.airing_done_today(now.timestamp() * 1000, tz)
        assert done == 1 and last == t0 + 12 * M
        p.airing_now = (int(now.timestamp() * 1000) - M, int(now.timestamp() * 1000) + 9 * M)
        done, last = p.airing_done_today(now.timestamp() * 1000, tz)
        assert done == 2 and last == p.airing_now[1]  # one under way counts
    finally:
        for z, w in old.items():
            cfg.mapping["zones"][z]["windows"] = w
        cfg.airing = old_air
        p.airing_now = None


def _see(svc):
    for s in svc.ha.world.states():
        svc.collector.states[s["entity_id"]] = s


def test_room_override_until_reached(client):
    svc = client.svc
    world = svc.ha.world
    zi = svc.planner.cfg.layout_obj().zone_index("living")
    world.x[zi] = 20.0
    _see(svc)
    o = client.post("/api/overrides", json={"zone": "Wohnzimmer", "target": 23}).json()
    assert o["zone"] == "living" and o["direction"] == "up" and o["ends_at"] is None
    assert [x["id"] for x in client.get("/api/overrides").json()] == [o["id"]]
    r = client.post("/api/plan").json()
    assert r["plan"]["comfort"]["living"][0] == 23.0
    assert r["info"]["schedule"]["function"]["living"][0] == "override-up"
    t = r["plan"]["t"]
    soon = [v for x, v in zip(t, r["plan"]["share"]["living"]) if x < t[0] + 15 * 60_000]
    assert max(soon) > 0.5  # heats at once (after the compressor's pause), whatever the price
    assert world.extra["sensor.climate_optimizer_override_living"][0] == "23"
    # held until it should be reached (and a little), not the whole plan: after it, the rules again
    fn = r["info"]["schedule"]["function"]["living"]
    assert fn[-1] != "override-up" and fn.count("override-up") < len(fn) / 3
    r = client.post("/api/plan").json()  # the next plan knows from this one when it gets there
    reach = svc.planner.overrides.reach_times(t[0], {"living": 20.0}, svc.planner.state.plan)
    assert reach[o["id"]] < t[0] + 6 * 3.6e6
    shown = client.get("/api/status").json()["overrides"][0]
    assert t[0] < shown["planned_until"] < t[0] + 6 * 3.6e6  # the overview says until when
    # reached: back to the plan as it was
    world.x[zi] = 23.0
    _see(svc)
    r = client.post("/api/plan").json()
    assert client.get("/api/overrides").json() == []
    assert r["plan"]["comfort"]["living"][0] != 23.0 or r["info"]["schedule"]["function"]["living"][0] != "override-up"
    assert world.extra["sensor.climate_optimizer_override_living"][0] == "off"


def test_room_override_by_a_time_and_held(client):
    import time as _t

    svc = client.svc
    now = _t.time() * 1000
    at = now + 3 * 3.6e6
    o = client.post("/api/overrides", json={"zone": "office", "target": 22.5, "at": int(at), "hold_min": 60}).json()
    assert o["ready_at"] == int(at)
    r = client.post("/api/plan").json()
    t = r["plan"]["t"]
    k = next(i for i, x in enumerate(t) if x >= at + 15 * 60_000)
    assert r["plan"]["comfort"]["office"][0] != 22.5 and r["plan"]["comfort"]["office"][k] == 22.5
    # reached and held: it stays an hour, then goes
    ov = svc.planner.overrides.items[0]
    ov.ready_at, ov.reached = int(now - 2 * 3.6e6), int(now - 30 * 60_000)
    assert svc.planner.overrides.tick(now, {}) == []
    ov.reached = int(now - 61 * 60_000)
    assert [why for _, why in svc.planner.overrides.tick(now, {})] == ["held as long as asked"]
    client.delete("/api/overrides?zone=office")


def test_run_override_starts_the_heater_at_once(client):
    svc = client.svc
    world = svc.ha.world
    world.units["bath"]["on"] = False
    world.pokes.clear()
    o = client.post("/api/overrides", json={"unit": "climate.bath_proxy", "run_min": 15, "toggle": True}).json()
    assert o["unit"] == "bath" and o["end"] - o["created"] == 15 * 60_000
    assert ["climate.bath_proxy"] in world.pokes  # told to ask now ...
    assert world.units["bath"]["on"] and world.units["bath"]["answer"]["force"]  # ... and running
    a = client.post("/api/v1/command", json=world.request("bath")).json()
    assert a["hvac_mode"] == "heat" and a["force"] and a["reason"].startswith("asked to run until")
    r = client.post("/api/plan").json()
    assert r["plan"]["share"]["bath"][0] > 0.99
    assert world.extra["sensor.climate_optimizer_run_bath"][0] == "on"
    # pressed again: over
    assert client.post("/api/overrides", json={"unit": "bath", "toggle": True}).json() == {"cancelled": True, "unit": "bath"}
    assert svc.planner.overrides.run_for("bath", o["created"] + 60_000) is None
    # a run that is over goes by itself
    o = client.post("/api/overrides", json={"unit": "bath", "run_min": 15}).json()
    svc.planner.overrides.items[-1].end = o["created"] - 1
    client.post("/api/plan")
    assert client.get("/api/overrides").json() == []
    assert world.extra["sensor.climate_optimizer_run_bath"][0] == "off"


def test_runs_and_targets_can_cap_the_fan_level(client):
    """A run or a room's target at most at a fan level: the plan keeps to it, and so does the answer."""
    svc = client.svc
    world = svc.ha.world
    try:
        o = client.post("/api/overrides", json={"unit": "living", "run_min": 30, "max_level": 1}).json()
        assert o["max_level"] == 1
        client.post("/api/plan")
        a = client.post("/api/v1/command", json=world.request("living")).json()
        assert a["hvac_mode"] != "off" and a["fan_level"] <= 1
        client.delete("/api/overrides?unit=living")
        # a room's target, the level by number; a name the units do not have is refused
        o = client.post("/api/overrides", json={"zone": "office", "target": 23, "max_level": 0}).json()
        assert o["max_level"] == 0
        assert client.post("/api/overrides", json={"zone": "office", "target": 23, "max_level": "turbo"}).status_code == 422
        assert client.post("/api/overrides", json={"zone": "office", "target": 23, "max_level": 9}).status_code == 422
        caps = svc.planner.overrides.caps("office", "office", np.array([o["created"], o["created"] + 300_000], float), o["created"])
        assert caps[0] == 0
    finally:
        client.delete("/api/overrides?zone=office")
        client.delete("/api/overrides?unit=living")


def test_override_validation(client):
    assert client.post("/api/overrides", json={"zone": "Keller", "target": 22}).status_code == 422
    assert client.post("/api/overrides", json={"zone": "living", "target": 40}).status_code == 422
    assert client.post("/api/overrides", json={"zone": "living"}).status_code == 422
    assert client.post("/api/overrides", json={"unit": "nothing", "run_min": 15}).status_code == 422
    assert client.post("/api/overrides", json={"unit": "bath", "run_min": 999}).status_code == 422


def test_calendar_temperature_event(client):
    client.put("/api/config", json={"calendar": "calendar.klima"})
    try:
        pv = client.get("/api/schedule/preview?days=7&refresh=true").json()
        ev = next(e for e in pv["calendar"]["events"] if e["summary"] == "Büro: 22,5 °C")
        assert ev["effect"] == "22.5 °C in Office"
        k = (4 * 24 + 8) * 2
        assert pv["target"]["office"][k] == 22.5 and pv["event_zone"]["office"][k]
        assert pv["target"]["office"][k - 4] is None
    finally:
        client.put("/api/config", json={"calendar": ""})


def test_energy_per_day_planned_and_measured(client):
    svc = client.svc
    svc.store.put("forecasts", {})
    client.post("/api/plan")
    fc = svc.store.get("forecasts")
    assert len(fc) == 1
    (day, f), = fc.items()
    assert f["hours"] and all(v >= 0 for v in f["hours"].values())
    client.post("/api/plan")  # the day's first plan stays the one kept
    assert svc.store.get("forecasts")[day]["made"] == f["made"]
    days = client.get("/api/energy/days?days=3").json()
    assert [d["date"] for d in days][-1] == day and len(days) == 3
    today = days[-1]
    assert today["forecast_made"] == f["made"] and today["planned_day_kwh"] > 0
    assert today["compared_hours"] == 0 and today["planned_kwh"] is None  # the plan's hours have not come yet
    assert 23 <= len(today["hours"]) <= 25
    assert days[0]["planned_kwh"] is None and days[0]["measured_day_kwh"] > 0  # the demo's history: measured only
    # an hour that has come and gone, planned and measured, is compared
    t = days[0]["hours"][5][0]
    svc.store.put("forecasts", {**svc.store.get("forecasts"), days[0]["date"]: {"made": t - 1, "hours": {str(t): 0.5}, "eur": 0.1}})
    d0 = client.get("/api/energy/days?days=3").json()[0]
    assert d0["compared_hours"] == 1 and d0["planned_kwh"] == 0.5 and d0["measured_kwh"] is not None


def test_days_kept_for_the_months_and_years(client):
    from climate_optimizer import energy

    svc = client.svc
    svc.store.put(energy.DAILY, {})
    n = energy.snapshot(svc)
    kept = svc.store.get(energy.DAILY)
    today = datetime.now(svc.planner.tz()).date().isoformat()
    assert n == len(kept) > 0 and today not in kept  # finished days only
    # the demo's rows begin a week ago at this time of day: late in the evening, its first day is
    # a night hour or two with nothing running
    first = min(d for d, r in kept.items() if r["meas"])
    assert kept[first]["v"] == energy.METHOD and (datetime.fromisoformat(today) - datetime.fromisoformat(first)).days > energy.RECHECK_DAYS
    # kept as it was once its rows are gone; a day kept by an older way is reckoned anew while they last
    old = {**kept[first], "meas": 99.0}
    svc.store.put(energy.DAILY, {**kept, first: old, "2020-01-01": {**old, "v": 1}})
    energy.snapshot(svc)
    again = svc.store.get(energy.DAILY)
    assert again[first]["meas"] == 99.0 and again["2020-01-01"]["meas"] == 99.0
    svc.store.put(energy.DAILY, {**kept, first: {**old, "v": 1}})
    energy.snapshot(svc)
    assert svc.store.get(energy.DAILY)[first]["meas"] == kept[first]["meas"]
    m = client.get("/api/energy/bars?view=month").json()
    assert m["view"] == "month" and m["bars"] and any(b.get("so_far") for b in m["bars"])
    y = client.get(f"/api/energy/bars?view=year&at={first[:4]}").json()
    assert len(y["bars"]) == 12 and y["total"]["meas"] > 0
    assert client.get("/api/energy/bars?view=all").json()["bars"][-1]["key"] == today[:4]


def test_retrain_due():
    from zoneinfo import ZoneInfo

    from climate_optimizer.app import retrain_due

    tz = ZoneInfo("Europe/Berlin")
    at3 = datetime(2026, 10, 31, 3, 5, tzinfo=tz)
    evening = datetime(2026, 10, 30, 21, 28, tzinfo=tz).timestamp()
    assert retrain_due(evening, at3, 3)  # a training by hand in the evening does not skip the night's
    assert not retrain_due(datetime(2026, 10, 31, 3, 1, tzinfo=tz).timestamp(), at3, 3)  # done this hour already
    assert not retrain_due(evening, at3.replace(hour=4), 3)


def test_a_run_stopped_by_hand_goes_off_at_once(client):
    """Stopped: plan without it, then tell the proxy, which stops past its own minimum cycle."""
    import time as _t

    svc = client.svc
    world = svc.ha.world
    zi = svc.planner.cfg.layout_obj().zone_index("bath")
    world.x[zi] = 25.0  # warm: once the run is over, the plan has the heater off
    _see(svc)
    client.post("/api/overrides", json={"unit": "bath", "run_min": 15})
    assert world.units["bath"]["on"]
    world.pokes.clear()
    assert client.post("/api/overrides", json={"unit": "bath", "toggle": True}).json()["cancelled"]
    for _ in range(100):  # the plan and the poke come in the background
        if world.pokes:
            break
        _t.sleep(0.1)
    assert ["climate.bath_proxy"] in world.pokes
    ans = world.units["bath"]["answer"]
    assert ans["hvac_mode"] == "off" and ans["force"] and not world.units["bath"]["on"]


def test_quiet_rule_caps_the_answer(client):
    svc = client.svc
    world = svc.ha.world
    rules = client.get("/api/config").json()["rules"]
    quiet = {"id": "quiet", "name": "quiet", "action": "max_level", "units": ["living"], "level": 0, "start": "00:00", "end": "24:00"}
    client.put("/api/config", json={"rules": rules + [quiet]})
    zi = svc.planner.cfg.layout_obj().zone_index("living")
    world.x[zi] = 17.0  # cold: it would run high
    _see(svc)
    try:
        r = client.post("/api/plan").json()
        assert all(c == 0 for c in r["info"]["schedule"]["max_level"]["living"])
        a = client.post("/api/v1/command", json=world.request("living")).json()
        if a.get("hvac_mode") not in (None, "off"):
            assert a["fan_level"] == 0
        pv = client.get("/api/schedule/preview?days=1").json()
        assert pv["max_level"]["living"][0] == 0 and pv["max_level"]["office"][0] is None
    finally:
        client.put("/api/config", json={"rules": rules})


def test_airing_can_be_skipped(client):
    import time as _t

    svc = client.svc
    world = svc.ha.world
    client.put("/api/config", json={"airing": {"enabled": True}})
    svc.planner.airing_done_today = lambda *a: (0, None)
    try:
        r = client.post("/api/plan").json()
        first = r["plan"]["airing"][0] if r["plan"]["airing"] else None
        out = client.post("/api/airing/skip", json={"skip": "2h"}).json()
        now = _t.time() * 1000
        assert abs(out["skipped_until"] - (now + 2 * 3.6e6)) < 60_000
        r = client.post("/api/plan").json()
        assert all(a >= out["skipped_until"] for a, _ in r["plan"]["airing"])
        assert r["info"]["airing"]["skipped_until"] == out["skipped_until"]
        if first and first[0] < out["skipped_until"]:
            assert world.extra["sensor.climate_optimizer_airing"][0] != datetime.fromtimestamp(first[0] / 1000).astimezone().isoformat()
        today = client.post("/api/airing/skip", json={"skip": "today"}).json()["skipped_until"]
        d = datetime.fromtimestamp(today / 1000, svc.planner.tz())
        assert (d.hour, d.minute) == (0, 0) and d.date() > datetime.now(svc.planner.tz()).date()
        r = client.post("/api/plan").json()
        assert all(datetime.fromtimestamp(a / 1000, svc.planner.tz()).date() >= d.date() for a, _ in r["plan"]["airing"])
        assert client.post("/api/airing/skip", json={"skip": "soon"}).status_code == 422
        assert client.post("/api/airing/skip", json={"skip": ""}).json() == {"skipped_until": None}
        assert "skipped_until" not in client.post("/api/plan").json()["info"]["airing"]
    finally:
        del svc.planner.airing_done_today
        client.put("/api/config", json={"airing": {"enabled": False}})
        svc.store.put("airing_skip", {})


def test_close_windows_sensor(client):
    import time as _t

    svc = client.svc
    world = svc.ha.world
    eid = "binary_sensor.office_balkontuer"
    world.windows["office"] = True
    _see(svc)
    opened = svc.collector.states[eid]["last_changed"]
    try:
        client.post("/api/plan")
        state, attrs = world.extra["sensor.climate_optimizer_close_windows"]
        t_open = datetime.fromisoformat(opened.replace("Z", "+00:00")).timestamp() * 1000
        assert abs(datetime.fromisoformat(state).timestamp() * 1000 - (t_open + 10 * 60_000)) < 1000  # heating: after the airing minutes
        assert attrs["rooms"] == ["Office"] and "heat" in attrs["reason"]
        later = client.post("/api/windows/later", json={"minutes": 20}).json()["close_not_before"]
        client.post("/api/plan")
        state, _ = world.extra["sensor.climate_optimizer_close_windows"]
        assert abs(datetime.fromisoformat(state).timestamp() * 1000 - later) < 1000
        assert client.post("/api/windows/later", json={"minutes": 0}).status_code == 422
    finally:
        world.windows["office"] = False
        _see(svc)
    client.post("/api/plan")
    assert world.extra["sensor.climate_optimizer_close_windows"][0] == "unknown"
    assert not svc.store.get("close_later")


def test_windows_open_to_cool_are_closed_with_a_reason(client):
    from types import SimpleNamespace

    from climate_optimizer import mpc

    svc = client.svc
    p = svc.planner
    world = svc.ha.world
    world.windows["office"] = True
    _see(svc)
    held = p.airing_now
    p.airing_now = None
    svc.store.put("close_later", {})
    now = time.time() * 1000
    t = np.array([now - 60_000 + i * 15 * 60_000 for i in range(9)], float)
    zs = p.aired_zones(p.cfg.layout_obj())

    def ask(temp, tout, vent=(1, 1, 1, 0, 0, 0, 0, 0)):
        pl = SimpleNamespace(t=t, vent=np.array(vent, float), mode="cool",
                             temp={z: np.full(9, temp) for z in zs}, comfort={z: np.full(8, 22.0) for z in zs})
        pl.step_at = lambda ms: mpc.Plan.step_at(pl, ms)
        return p.close_suggestion(pl, {"tout": [tout] * 8}, now)

    try:
        assert ask(22.5, 15.0) == (t[3], "the rooms are cool enough then", True)
        assert ask(26.0, 25.5) == (t[3], "it is hardly cooler outside then", True)
        assert ask(26.0, 15.0) == (t[3], "longer would cost more than it saves", True)
        assert ask(26.0, 15.0, vent=(1,) * 8) == (None, "as far as the plan reaches", True)
        assert ask(26.0, 15.0, vent=(0,) * 8)[2] is False  # open, but not to cool
    finally:
        p.airing_now = held
        world.windows["office"] = False
        _see(svc)


def test_venting_sensor_and_rules(client):
    from climate_optimizer.comfort import Rule

    Rule.from_dict({"id": "v", "name": "v", "action": "no_venting"})
    client.put("/api/config", json={"airing": {"venting": True}})
    try:
        r = client.post("/api/plan").json()
        assert r["plan"]["vent"] is not None and "venting" in r["info"]
        state, attrs = client.svc.ha.world.extra["sensor.climate_optimizer_venting"]
        assert state == "unknown" or "until" in attrs  # the demo heats: rarely worth opening
    finally:
        client.put("/api/config", json={"airing": {"venting": False}})


def test_a_silent_thermometer_plans_from_its_last_reading(client):
    import time as _t

    svc = client.svc
    p = svc.planner
    eid = p.cfg.mapping["zones"]["bedroom"]["thermometer"]
    if _t.time() % 60 > 40:  # the demo reports every state anew at each minute: not in the middle of this
        _t.sleep(61.0 - _t.time() % 60)
    now = int(_t.time() * 1000)
    svc.store.add_rows(eid, [[now - 20 * 60_000, 15.2]])
    _see(svc)
    svc.collector.states[eid] = {**svc.collector.states[eid], "state": "unavailable"}
    try:
        r = client.post("/api/plan").json()
        zi = p.cfg.layout_obj().zone_index("bedroom")
        last = p.last_reading(eid, _t.time() * 1000)
        others = [x for i, x in enumerate(r["info"]["x0"][:5]) if i != zi]
        assert r["info"]["x0"][zi] == pytest.approx(last[1]) and last[0] >= now - 20 * 60_000
        assert any("bedroom" in n.lower() and "last reading" in n for n in r["info"]["notes"])
        st = client.get("/api/status").json()["zones"]["bedroom"]
        assert st["last_reading"][1] == pytest.approx(last[1])
    finally:
        _see(svc)


def test_the_plan_knows_what_it_told_the_proxies(client):
    """A unit just told to stop is off in the next plan, its pause counted from then,
    even while the proxy still reports it heating."""
    import time as _t

    svc = client.svc
    p = svc.planner
    now = _t.time() * 1000
    p._answered["living"] = [False, now - 2 * 60_000, now - 30_000]
    try:
        r = client.post("/api/plan").json()  # fresh, no hold; the pause still holds
        t = r["plan"]["t"]
        early = [v for x, v in zip(t, r["plan"]["share"]["living"]) if x < now + 5 * 60_000]
        assert max(early) < 0.01
    finally:
        p._answered.pop("living", None)


def test_a_heater_is_off_a_moment_after_its_run(client):
    import time as _t

    svc = client.svc
    world = svc.ha.world
    zi = svc.planner.cfg.layout_obj().zone_index("bath")
    world.x[zi] = 17.0  # cold: the plan would have it on
    _see(svc)
    client.post("/api/overrides", json={"unit": "bath", "run_min": 15})
    world.pokes.clear()
    client.delete("/api/overrides?unit=bath")
    assert ["climate.bath_proxy"] in world.pokes  # at once, not after the plan
    a = client.post("/api/v1/command", json=world.request("bath")).json()
    assert a["hvac_mode"] == "off" and a["force"] and a["reason"] == "run over"
    svc.planner._run_over["bath"] = _t.time() * 1000 - 3 * 60_000  # the moment is over: the plan again
    client.post("/api/plan")
    a = client.post("/api/v1/command", json=world.request("bath")).json()
    assert a["reason"] != "run over"
    svc.planner._run_over.pop("bath", None)


def test_setpoint_power_control_is_noted(client):
    p = client.svc.planner
    body = client.svc.ha.world.request("living")
    p.command(body, now_ms=1_000_000)
    assert "climate.living_proxy" not in (client.svc.store.get("power_control") or {})  # fan control: nothing to note
    sp = {**body, "power_control": "setpoint", "setpoint_offsets": [1, 2, 3], "source_fan_modes": ["+1 K", "+2 K", "+3 K"]}
    p.command(sp, now_ms=2_000_000)
    p.command(sp, now_ms=3_000_000)  # the same again: since stays
    pc = client.svc.store.get("power_control")["climate.living_proxy"]
    assert pc["mode"] == "setpoint" and pc["since"] == 2_000_000 and pc["fan_modes_before"] == body["source_fan_modes"]
    u = p.mapping()["units"]["living"]
    assert u["fan_modes"] == ["+1 K", "+2 K", "+3 K"] and u["setpoint_offsets"] == [1.0, 2.0, 3.0]
    assert u["power_since"] == 2_000_000 and p.power_switch() == 2_000_000
    from climate_optimizer.trainer import power_window
    day = 864e5
    assert power_window(0, 2 * day, 3 * day)[0] == 0  # one day of it: all days still
    assert power_window(0, 2 * day, 6 * day)[0] == 2 * day  # three: those alone
    assert power_window(5 * day, 2 * day, 6 * day) == (5 * day, None)  # out of the window anyway
    p.command({**sp, "setpoint_offsets": [1, 2, 4]}, now_ms=3_500_000)  # other offsets: what is learned holds along them
    assert client.svc.store.get("power_control")["climate.living_proxy"]["since"] == 2_000_000
    p.command({**sp, "setpoint_fan_modes": ["quiet", "low", "high"]}, now_ms=3_600_000)  # other fan modes: anew
    assert client.svc.store.get("power_control")["climate.living_proxy"]["since"] == 3_600_000
    p.command(body, now_ms=4_000_000)  # back to fan control
    client.svc.store.put("power_control", {})
    client.svc.store.put("fan_modes", {})


def test_earlier_models_can_be_used_again(client):
    p, store = client.svc.planner, client.svc.store
    first = p.params.to_dict()
    rep = {"finished": 1.0, "rmse_val": [0.5, 0.7], "days": {"train": [1, 2], "val": [3]}}
    a = p.remember_model(first, first, rep)
    second = json.loads(json.dumps(first))
    second["units"]["living"]["heat"] = [9.0 for _ in second["units"]["living"]["heat"]]
    b = p.remember_model(second, second, {**rep, "finished": 2.0})
    p.params, p.report = Params.from_dict(second), {**rep, "finished": 2.0}
    ms = client.get("/api/model").json()["models"]
    assert [m["id"] for m in ms][:2] == [b, a] and ms[0]["current"] and ms[1]["rmse_val"] == 0.6
    assert client.post(f"/api/model/use/{a}").json()["ok"]
    assert p.params.units["living"]["heat"] == first["units"]["living"]["heat"]
    m = client.get("/api/model").json()
    assert m["kept"] and m["models"][1]["current"]
    assert client.post("/api/model/use/nope").status_code == 404
    store.put("model_kept", None)


def test_trying_every_level(client):
    import time as _t

    import numpy as np

    p = client.svc.planner
    assert client.post("/api/model/explore", json={"days": 99}).status_code == 422
    ex = client.post("/api/model/explore", json={"days": 1}).json()["explore"]
    assert client.get("/api/model").json()["explore"]["until"] == ex["until"]
    now = _t.time() * 1000
    t = np.arange(now, now + 2 * 864e5, 15 * 60_000)
    a, b = p.explore_caps(0, 4, t, p.tz()), p.explore_caps(1, 4, t, p.tz())
    inside = t[:-1] < ex["until"]
    assert set(a[inside]) == {0.0, 1.0, 2.0, 3.0} and np.isnan(a[~inside]).all()  # every level, then any
    assert (a[inside] != b[inside]).all()  # the units take different turns
    r = client.post("/api/plan").json()
    assert any("Trying every level" in n for n in r["info"]["notes"])
    client.post("/api/model/explore", json={"days": 0})
    assert client.get("/api/model").json()["explore"] is None


def test_a_window_counts_once_open_a_moment(client):
    svc = client.svc
    world = svc.ha.world
    world.windows["office"] = True
    _see(svc)
    try:
        r = client.post("/api/plan").json()
        assert any("window just opened" in n for n in r["info"]["notes"])
        eid = "binary_sensor.office_balkontuer"
        st = svc.collector.states[eid]
        st["last_changed"] = datetime.fromtimestamp(datetime.fromisoformat(st["last_changed"].replace("Z", "+00:00")).timestamp() - 180).isoformat()
        r = client.post("/api/plan").json()
        assert not any("window just opened" in n for n in r["info"]["notes"])
    finally:
        world.windows["office"] = False
        _see(svc)


def test_planning_with_a_fixed_tariff(client):
    old = client.get("/api/config").json()["prices"]
    r = client.put("/api/config", json={"prices": {**old, "source": "fixed", "fixed_price": 0.31,
                                                   "fixed_periods": [{"start": "22:00", "end": "06:00", "price": 0.22}]}})
    assert r.status_code == 200, r.text
    try:
        plan = client.post("/api/plan").json()["plan"]
        assert set(round(p, 3) for p in plan["price"]) == {0.31, 0.22} and plan["t"][-1] - plan["t"][0] >= 24 * 3.6e6
        assert client.put("/api/config", json={"prices": {**old, "source": "fixed", "fixed_periods": [
            {"start": "22:00", "end": "6", "price": 0.2}]}}).status_code == 422
    finally:
        client.put("/api/config", json={"prices": old})


def test_a_training_keeps_the_model_it_replaces(client, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from climate_optimizer import trainer as trainer_mod

    p, store = client.svc.planner, client.svc.store
    store.put("models", [])
    old = p.params.to_dict()
    new = json.loads(json.dumps(old))
    new["units"]["living"]["heat"] = [7.0 for _ in new["units"]["living"]["heat"]]
    p.report = p.report or {"finished": 1.0}
    seen = []
    monkeypatch.setattr(trainer_mod, "train_job", lambda *a, **k: seen.append(a) or {"params": new, "checked": new, "report": {"rmse_val": [0.5]}})
    from climate_optimizer.config import TrainExclude
    monkeypatch.setattr(client.svc.cfgs.config, "train_exclude", [TrainExclude(start="2026-11-12T08:00", end="2026-11-12T20:00", note="gas heating")])
    t = trainer_mod.Trainer(p)
    t._pool = ThreadPoolExecutor(1)
    asyncio.run(t.run())
    assert t.error is None, t.error
    (a, b, why), = seen[0][-2]  # the time not to train on, handed on in ms
    assert b - a == 12 * 3.6e6 and why == "gas heating"
    assert seen[0][-1] == {"check_share": 0.25, "training_effort": 60, "exclude_after_h": 6.0}  # as Settings has them
    hist = store.get("models")
    assert hist[0]["params"]["units"]["living"]["heat"] == new["units"]["living"]["heat"]
    assert hist[1]["params"]["units"]["living"]["heat"] == old["units"]["living"]["heat"]  # the one before, kept
    p.params = Params.from_dict(old)
    store.put("params", old)
    store.put("models", [])


def test_a_new_home_assistant_address_needs_its_token_again(client):
    cfgs = client.svc.cfgs
    old = cfgs.config.ha.model_dump()
    try:
        cfgs.config.ha.token = "secret"
        url = cfgs.config.ha.url
        client.put("/api/config", json={"ha": {"url": url, "token": "********"}})  # the same address: kept
        assert cfgs.config.ha.token == "secret"
        client.put("/api/config", json={"ha": {"url": "http://elsewhere.example:8123", "token": "********"}})
        assert cfgs.config.ha.token == ""  # not sent to another address
    finally:
        client.put("/api/config", json={"ha": old})


def test_an_empty_setting_keeps_its_default(client):
    from climate_optimizer import mpc

    assert mpc.Settings.from_dict({"min_run_min": None}).min_run_min == mpc.Settings().min_run_min


def test_tariffs_compared(client):
    old = client.get("/api/config").json()
    r = client.put("/api/config", json={"prices": {**old["prices"], "monthly_fee": 10.0}, "tariffs": [
        {"name": "Fixed", "price": 0.30, "monthly_fee": 12.0},
        {"name": "Day and night", "price": 0.34, "periods": [{"start": "22:00", "end": "06:00", "price": 0.24}]}]})
    assert r.status_code == 200, r.text
    try:
        res = client.get("/api/tariffs/compare?days=7").json()
        assert res["days"] > 1 and res["kwh"] > 0 and res["phases"] >= 1
        now, fixed, dn = res["tariffs"]
        assert now["current"] and fixed["name"] == "Fixed" and now["diff_month_eur"] == 0
        assert abs(fixed["energy_eur"] - 0.30 * res["kwh"]) < 0.05 * res["kwh"] * 0.30 + 0.01  # one price: the kWh at it
        assert abs(fixed["fee_eur"] - 12.0 * res["days"] / (365.25 / 12)) < 0.05
        assert 24 <= dn["ct_per_kwh"] <= 34
        assert abs(fixed["month_eur"] - fixed["total_eur"] / res["days"] * 365.25 / 12) < 0.01 * fixed["month_eur"]
    finally:
        client.put("/api/config", json={"prices": old["prices"], "tariffs": []})


def test_plans_are_corrected_by_their_misses(client):
    """The planner's side: the misses over the last hour of its recent grid move the stored
    correction (once per five minutes), and the plan carries it."""
    import sys as _sys

    _sys.path.insert(0, "tests")
    from test_model import _grid_and_hidden

    from climate_optimizer.model.correction import with_correction

    p, store = client.svc.planner, client.svc.store
    layout, params = p.model()
    g, (Tm, Tw) = _grid_and_hidden(with_correction(params, {"living": -0.4}), layout)
    store.put("correction", {})
    k = 40 * 12
    while g.open[k - 13:k + 1].any():  # an hour without a window open
        k += 1
    cut = {f: (getattr(g, f)[:k + 1] if isinstance(getattr(g, f), np.ndarray) and len(getattr(g, f)) == g.K else getattr(g, f))
           for f in g.__dataclass_fields__}
    cut["ac_frac"] = {u: a[:k + 1] for u, a in g.ac_frac.items()}
    cut["heater_kw"] = {u: a[:k + 1] for u, a in g.heater_kw.items()}
    cut["others"] = [a[:k + 1] for a in g.others]
    g2 = type(g)(**cut)
    recent = {"grid": g2, "Tm": Tm[:k + 1], "Tw": Tw[:k + 1], "how": ""}
    now = float(g2.t[-1]) + 6 * 60_000
    zones = p.update_correction(now, layout, params, recent)
    assert zones["living"]["kw"] < -0.005 and zones["living"]["miss"] > 0  # the model ends it too warm: less heat
    assert p.update_correction(now + 60_000, layout, params, recent) == zones  # not again within five minutes
    stale = p.update_correction(now + 60 * 60_000, layout, params, recent)  # readings an hour old: only fades
    assert zones["living"]["kw"] <= stale["living"]["kw"] < 0
    store.put("correction", {})


def test_a_correction_left_long_ago_has_faded(client, monkeypatch):
    """One last moved long ago (the optimizer down, an older version's) has faded as it would have
    since, and what it missed by starts afresh; one moved ten minutes ago fades by a step only."""
    import types

    from climate_optimizer.model import correction

    p, store = client.svc.planner, client.svc.store
    layout, params = p.model()
    monkeypatch.setattr(correction, "hour_misses", lambda *a, **k: {z: 0.0 for z in layout.zone_ids})
    monkeypatch.setattr(correction, "hour_response", lambda *a, **k: 0.5)
    now = 1_800_000_000_000.0
    recent = {"grid": types.SimpleNamespace(K=20, t=np.array([now - 5 * 60_000]), step_min=5), "Tm": None, "Tw": None}
    old = {"kw": -0.4, "err": 0.8, "miss": 0.9}
    store.put("correction", {"t": int(now - 30 * 864e5), "zones": {"office": dict(old)}})
    office = p.update_correction(now, layout, params, recent)["office"]
    assert abs(office["kw"]) < 1e-3 and office["miss"] == 0.0 and office["err"] == 0.0
    store.put("correction", {"t": int(now - 10 * 60_000), "zones": {"office": dict(old)}})
    office = p.update_correction(now, layout, params, recent)["office"]
    assert office["kw"] == pytest.approx(-0.4, abs=0.01) and office["err"] == pytest.approx(0.72)
    # the model alone, without the 0.4 kW the room loses beyond it, ends it 0.2 K warmer still
    assert office["miss"] == pytest.approx(0.9 * 0.9 + 0.1 * 0.5 * 0.4, abs=0.002)
    store.put("correction", {})


def test_a_correction_switched_off_is_learned_but_not_planned_with(client, monkeypatch):
    """Switched off, the plans leave the correction out, but it is kept up to date: switched on, the
    plans have it as it is now, not as it was when last on."""
    p, store = client.svc.planner, client.svc.store
    now = time.time() * 1000 + 10 * 60_000  # ahead of the plans on the clock: they leave it alone meanwhile
    inputs = {"prices": [(int(now - 3.6e6), int(now + 48 * 3.6e6), 0.3)], "events": [], "errors": [],
              "forecast": {"t": np.array([now - 3.6e6, now + 48 * 3.6e6]), "temp": np.array([5.0, 5.0]),
                           "cloud": np.array([0.5, 0.5]), "rh": np.array([np.nan, np.nan])}}
    store.put("correction", {"t": int(now - 6 * 60_000), "zones": {"living": {"kw": -0.3, "err": 0.0, "miss": 0.5}}})
    monkeypatch.setitem(client.svc.cfgs.config.settings, "plan_correction", False)
    _, info = p.build_problem(now, inputs)
    assert info["correction"] == {}
    assert store.get("correction")["t"] == int(now)  # moved on all the same
    monkeypatch.setitem(client.svc.cfgs.config.settings, "plan_correction", True)
    _, info = p.build_problem(now + 60_000, inputs)
    assert info["correction"]["living"]["kw"] < -0.2
    store.put("correction", {})


def test_when_plans_start(client):
    from climate_optimizer import mpc

    p = client.svc.planner
    took = list(p._plan_took)
    try:
        p._plan_took.clear()
        assert p.plan_lead(mpc.Settings()) == 150  # a few plans first
        p._plan_took.extend([1.7, 2.0, 1.5])
        assert p.plan_lead(mpc.Settings()) == 60  # quick plans: a minute ahead, on fresher readings
        p._plan_took.extend([100.0] * 5)
        assert p.plan_lead(mpc.Settings()) == 180  # slow ones: started earlier, done in time
        p._plan_took.extend([400.0] * 5)
        assert p.plan_lead(mpc.Settings()) == 270
        assert p.plan_lead(mpc.Settings(plan_lead_s=200)) == 200  # as set
        info = client.post("/api/plan").json()["info"]
        assert info["plan_seconds"] >= info["solve_seconds"] >= 0
        assert client.get("/api/status").json()["plan_lead_s"] > 0
    finally:
        p._plan_took.clear()
        p._plan_took.extend(took)


def test_a_plan_under_way_shows(client):
    import threading
    import time as _t

    from climate_optimizer import mpc

    p = client.svc.planner
    for _ in range(600):  # the plan made on starting may still be under way
        st = client.get("/api/status").json()["plan"]
        if st["running"] is None:
            break
        _t.sleep(0.05)
    assert st["running"] is None and st["time_limit_s"] > 0
    real = mpc.solve
    gate = threading.Event()

    def slow(pr, *a):
        gate.wait(10)
        return real(pr, *a)

    mpc.solve = slow
    try:
        done = threading.Thread(target=lambda: client.post("/api/plan"))
        done.start()
        for _ in range(100):
            run = client.get("/api/status").json()["plan"]["running"]
            if run and run["stage"] == "solving":
                break
            _t.sleep(0.05)
        assert run and run["stage"] == "solving" and run["seconds"] >= 0 and run["since"] > 0
    finally:
        gate.set()
        done.join(30)
        mpc.solve = real
    st = client.get("/api/status").json()["plan"]
    assert st["running"] is None and st["took_s"] is not None and p.waiting == 0


def test_store_reads_numeric_sensors_as_arrays(tmp_path):
    from climate_optimizer.model.dataset import parse_rows
    from climate_optimizer.store import Store

    st = Store(tmp_path / "s.db")
    st.add_rows("sensor.temp", [[1_000_000_000_000 + k * 60_000, 20.0 + k / 10] for k in range(50)] + [[1_000_000_000_000 + 50 * 60_000, None]])
    st.add_rows("sensor.odd", [[1_000_000_600_000, "unavailable"], [1_000_000_660_000, 3.0], [1_000_000_720_000, 4.0]])
    st.add_rows("climate.x", [[1_000_000_000_000, "heat", 21.0, 20.5, "heating", "auto", None]])
    a, b = 1_000_000_000_000 + 5 * 60_000, 1_000_000_000_000 + 60 * 60_000
    ex = st.export(["sensor.temp", "sensor.odd", "climate.x"], a, b, {}, None)
    assert set(ex["series"]) == {"sensor.temp"} and set(ex["history"]) == {"sensor.odd", "climate.x"}
    t, v = ex["series"]["sensor.temp"]
    assert t[0] == 1_000_000_000_000 + 4 * 60_000 and np.isnan(v[-1])  # the row before, and none as nan
    # read as arrays or row by row, the same
    rows = {"sensor.temp": st.rows("sensor.temp", a, b)}
    p1 = parse_rows({**ex, "history": {**ex["history"]}})
    p2 = parse_rows({"meta": {}, "history": {**ex["history"], **rows}})
    for e in ("sensor.temp", "sensor.odd"):
        assert np.array_equal(p1.num[e][0], p2.num[e][0]) and np.allclose(p1.num[e][1], p2.num[e][1], equal_nan=True)


def test_slow_results_are_kept_a_while():
    import asyncio

    from climate_optimizer.app import Computed

    import time as _t

    calls = []

    def work():
        _t.sleep(0.05)
        calls.append(1)
        return len(calls)

    async def go():
        c = Computed(ttl_s=60)
        a, b = await asyncio.gather(c.get("k", work), c.get("k", work))  # asked twice at once: worked out once
        assert a == b == 1 and await c.get("k", work) == 1
        assert await c.get("other", work) == 2
        c.ttl = 0
        assert await c.get("k", work) == 3

    asyncio.run(go())


def test_plans_on_the_clock_start_from_the_last_plan(client):
    p = client.svc.planner
    client.post("/api/plan")
    client.post("/api/plan")  # asked for (as after an override): from the plan before too
    last = lambda: client.get("/api/history?hours=24").json()["plan_took"][-1]
    assert any(x[3] == "warm" for x in last()[3]), last()
    client.portal.call(p.replan)  # on the clock: from the plan before (in its mode)
    assert any(x[3] == "warm" for x in last()[3]), last()


def test_away_puts_every_room_in_one_function_until_then(client):
    import time as _t

    try:
        a = client.post("/api/away", json={"function": "Frost protection only", "hours": 24}).json()["away"]
        assert a["function"] == "frost" and a["until"] > _t.time() * 1000 + 23 * 3.6e6
        assert client.get("/api/status").json()["away"]["function"] == "frost"
        r = client.post("/api/plan").json()
        fn = r["info"]["schedule"]["function"]
        assert all(fn[z][0] == "frost" for z in fn), fn
        t = r["plan"]["t"]
        back = next(k for k, x in enumerate(t) if x > a["until"] + 30 * 60_000)
        assert any(fn[z][back] != "frost" for z in fn)  # back to the rules once home
        assert client.post("/api/away", json={"function": "nope", "hours": 2}).status_code == 422
        assert client.post("/api/away", json={"hours": 0}).status_code == 422
        assert client.post("/api/away", json={"until": "18:00"}).json()["away"]["function"] == "frost"  # by default
    finally:
        client.delete("/api/away")
    assert client.get("/api/away").json()["away"] is None


def test_outdoor_now_from_the_outdoor_units_thermometer(client, monkeypatch):
    import time as _t
    from datetime import datetime, timezone

    svc = client.svc
    p = svc.planner
    m = dict(svc.cfgs.config.mapping)
    monkeypatch.setattr(svc.cfgs.config, "mapping", {**m, "outdoor_unit": "sensor.aussen_klima"})
    svc.store.put("outdoor_fit", {"offset": 1.0, "sun": [0.0, 0.0, 3.0, 0.0], "dark": 100, "lit": 100})
    try:
        now = _t.time() * 1000
        bal = p.live(m.get("outdoor"))
        svc.collector.states["sensor.aussen_klima"] = {"state": "4.5", "last_updated": datetime.now(timezone.utc).isoformat()}
        p._answered["living"] = [True, now - 20 * 60_000, now, "heat"]  # on for 20 minutes
        assert p.outdoor_now(now) == pytest.approx(3.5)
        p._answered["living"] = [False, now - 20 * 60_000, now, None]
        saved = {}
        for u in ("office", "bedroom", "living"):  # nothing running: the other, less the sun on it
            e = m["units"][u]["proxy"]
            saved[e] = st = svc.collector.states.get(e) or {}
            svc.collector.states[e] = {**st, "attributes": {**(st.get("attributes") or {}), "hvac_action": "idle"}}
        assert p.outdoor_now(now) <= bal + 1e-9
        svc.collector.states.update(saved)
    finally:
        svc.store.put("outdoor_fit", None)
        svc.collector.states.pop("sensor.aussen_klima", None)
        p._answered.pop("living", None)


def test_defrosts_are_listed(client):
    d = client.get("/api/defrost?days=3").json()
    assert {"days", "events", "bands"} <= set(d) and d["days"] == 3
    import gzip as _gz

    diag = json.loads(_gz.decompress(client.get("/api/diagnostics?days=3").content))
    m = client.svc.cfgs.config.mapping
    assert set(diag["minutes"]) <= {m.get("phase"), m.get("outdoor_unit")}


def test_a_target_is_reached_in_the_plan_before_as_far_as_it_gets():
    """The plan aims at the edge of the target's deadband (and may stay a hair short of it, or
    further where heat is dear or short): reached there, or where it gets no nearer; held without
    getting nearer, soon; a plan before that did not hold the target at all: a guess."""
    import types

    from climate_optimizer.overrides import MIN, Overrides
    from climate_optimizer.store import Store

    ov = Overrides(Store(":memory:"))
    now = 1_800_000_000_000.0
    o = ov.add_target("living", 23.0, now, 20.5, hold_min=30)
    t = now + np.arange(0, 49) * 5 * MIN  # four hours of five-minute steps
    rise = lambda top: np.minimum(20.5 + np.arange(49) * 0.1, top)  # 1.2 K an hour, up to top

    def prev(temp, comfort=23.0):
        return types.SimpleNamespace(t=t, temp={"living": temp}, comfort={"living": np.full(48, comfort)})

    hour = lambda x: round((x - now) / 3.6e6, 2)
    assert hour(ov.reach_times(now, {}, prev(rise(22.7999)))[o.id]) == pytest.approx(23 * 5 / 60, abs=0.09)  # a hair short
    got = ov.reach_times(now, {}, prev(rise(22.4)))[o.id]  # well short: where it gets no nearer
    assert hour(got) == pytest.approx(19 * 5 / 60, abs=0.09)
    assert hour(ov.reach_times(now, {}, prev(np.full(49, 20.5)))[o.id]) == 0.5  # held, no nearer: soon
    assert hour(ov.reach_times(now, {"living": 20.5}, prev(rise(23.0), comfort=21.0))[o.id]) == 2.5  # not held: 1 K an hour
    assert ov.plan_end(o, now, {o.id: now + 3.6e6}) == now + 3.6e6 + 45 * MIN  # then held half an hour, and a quarter more


def test_the_limits_of_overrides_are_settings():
    import types

    from climate_optimizer.mpc import Settings
    from climate_optimizer.overrides import MIN, Overrides
    from climate_optimizer.store import Store

    st = Settings(override_reached_k=0.5, override_give_up_h=2.0, override_margin_min=60.0)
    ov = Overrides(Store(":memory:"), lambda: st)
    now = 1_800_000_000_000.0
    o = ov.add_target("living", 23.0, now, 20.0, hold_min=30)
    assert ov.plan_end(o, now, {o.id: now + 3.6e6}) == now + 3.6e6 + 90 * MIN  # half an hour held, an hour more
    assert ov.tick(now + 60_000, {"living": 22.6}) == [] and o.reached is not None  # within 0.5 K: reached
    o2 = ov.add_target("office", 23.0, now, 20.0)
    gone = dict((x.zone, why) for x, why in ov.tick(now + 2.1 * 3.6e6, {"office": 20.0}))
    assert gone["office"] == "not reached in 2 h"


def test_the_corrections_pace_and_limit_are_settings(client, monkeypatch):
    import types

    from climate_optimizer.model import correction

    p = client.svc.planner
    layout, params = p.model()
    monkeypatch.setitem(client.svc.cfgs.config.settings, "correction_limit_kw", 0.1)
    monkeypatch.setitem(client.svc.cfgs.config.settings, "correction_take_up_h", 0.1)
    monkeypatch.setattr(correction, "hour_misses", lambda *a, **k: {z: 3.0 for z in layout.zone_ids})
    monkeypatch.setattr(correction, "hour_response", lambda *a, **k: 0.05)
    client.svc.store.put("correction", {})
    now = 1_800_000_000_000.0
    grid = types.SimpleNamespace(K=20, t=np.array([now - 5 * 60_000]), step_min=5)
    for i in range(4):
        zones = p.update_correction(now + i * 5 * 60_000, layout, params, {"grid": grid, "Tm": None, "Tw": None})
        grid.t = grid.t + 5 * 60_000
    assert all(abs(c["kw"]) == pytest.approx(0.1) for c in zones.values())  # taken up at once, held to 0.1 kW
    client.svc.store.put("correction", {})


def test_models_kept_and_the_level_hold_are_settings(client, monkeypatch):
    p = client.svc.planner
    monkeypatch.setitem(client.svc.cfgs.config.settings, "models_kept", 2)
    monkeypatch.setitem(client.svc.cfgs.config.settings, "level_hold_min", 5.0)
    keep = client.svc.store.get("models"), client.svc.store.get("model_id")
    try:
        for _ in range(3):
            p.remember_model(p.params.to_dict(), None, {"finished": 1.0})
        assert len(client.svc.store.get("models")) == 2
        client.post("/api/overrides", json={"unit": "living", "run_min": 15})  # running: a level is chosen
        client.post("/api/plan")
        client.post("/api/v1/command", json=client.svc.ha.world.request("living"))
        assert p.dispatcher.hold_min == 5.0
        client.delete("/api/overrides?unit=living")
    finally:
        client.svc.store.put("models", keep[0] or [])
        client.svc.store.put("model_id", keep[1])


def test_how_long_the_outdoor_unit_has_run(tmp_path):
    """From the proxies' history: one unit taking over from another is no stop of the outdoor unit."""
    from climate_optimizer.planner import MIN, outdoor_run_min
    from climate_optimizer.store import Store

    st = Store(tmp_path / "s.db")
    L = default_layout()
    mapping = {"units": {u.id: {"proxy": f"climate.{u.id}"} for u in L.units}}
    now = 1_800_000_000_000
    row = lambda t, action: [t, "auto", 21.0, 20.5, action, "low", None]
    st.add_rows("climate.office", [row(now - 60 * MIN, "idle"), row(now - 20 * MIN, "heating"), row(now - 2 * MIN, "idle")])
    st.add_rows("climate.bedroom", [row(now - 60 * MIN, "idle"), row(now - 8 * MIN, "heating")])
    assert outdoor_run_min(st, mapping, L, now, 30) == pytest.approx(20.0)  # since the office started, not the bedroom
    assert outdoor_run_min(st, mapping, L, now, 15) == 15.0  # longer than asked about
    st.add_rows("climate.bedroom", [row(now - 1 * MIN, "idle")])
    assert outdoor_run_min(st, mapping, L, now, 30) == 0.0  # none runs: by the history, off
    st.add_rows("climate.living", [row(now - 30 * MIN, "idle"), row(now - 5 * MIN, "heating")])
    assert outdoor_run_min(st, mapping, L, now, 30) == pytest.approx(20.0)  # living took over before the bedroom stopped
