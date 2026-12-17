import json

import numpy as np
import pytest

from climate_optimizer.model import fit, synthetic
from climate_optimizer.model.dataset import build_grid, parse_rows
from climate_optimizer.model.layout import Layout, Params, default_layout, default_params
from climate_optimizer.model.thermal import build, zone_summary


@pytest.fixture(scope="module")
def trained():
    layout = default_layout()
    truth = default_params(layout)
    truth.zones["office"].update(Ca=0.35, Cm=1.4, Cw=4.0, Ham=0.25, Hmw=0.10, Hwo=0.020, H=0.008)
    truth.units["living"]["heat"] = [1.6, 2.6, 3.6, 4.4]
    truth.plant.update(eta=0.36)
    r = synthetic.run(days=8, seed=3, params=truth, realism=False)
    parsed = parse_rows(json.loads(json.dumps(synthetic.to_export(r))))  # through JSON, as from the store
    grid = build_grid(parsed, layout, synthetic.mapping_for(layout))
    old = dict(fit.FIT)
    fit.FIT.update(max_nfev=25, burn_in_h=24)
    try:
        res = fit.train(layout, grid)
    finally:
        fit.FIT.clear()
        fit.FIT.update(old)
    return layout, truth, grid, res, r


def test_layout_and_params_roundtrip():
    L = default_layout()
    assert Layout.from_dict(json.loads(json.dumps(L.to_dict()))) == L
    P = default_params(L)
    assert Params.from_dict(json.loads(json.dumps(P.to_dict()))).to_dict() == P.to_dict()
    with pytest.raises(ValueError):
        Layout.from_dict({**L.to_dict(), "links": [["office", "cellar"]]})


def test_discretization_is_exact_for_constant_inputs():
    L = default_layout()
    S = build(L, default_params(L))
    A1, B1 = S.discretize(1.0)
    A5, B5 = S.discretize(5 / 60)
    x = np.full(S.n, 20.0)
    u = np.zeros(S.m)
    u[S.nu] = 0.0  # tout
    u[S.nu + 7] = 1.0  # constant gains
    y1 = A1 @ x + B1 @ u
    y = x
    for _ in range(12):
        y = A5 @ y + B5 @ u
    assert np.allclose(y, y1, atol=1e-9)


def test_training_recovers_the_apartment(trained):
    layout, truth, grid, res, r = trained
    rep = res["report"]
    assert max(rep["rmse_val"]) < 0.35
    for z in layout.zone_ids:
        a, b = zone_summary(truth, z)["tau_h"], rep["zones"][z]["tau_h"]
        assert 0.5 * a < b < 2.0 * a, z
    m = res["params"]
    assert 0.25 < m.plant["eta"] < 0.5
    lv = m.units["living"]["heat"]
    assert all(x < y for x, y in zip(lv, lv[1:]))
    true_e = sum(synthetic.true_unit_energy(r, d, d + 864e5) for d in rep["days"]["val"])
    assert abs(rep["energy"]["sim"] - true_e) < 0.3 * true_e
    # checked on the held-back days, then learned once more with them
    rf = rep["refit"]
    assert rf["used"] and rf["days"] == len(rep["days"]["train"]) + len(rep["days"]["val"])
    assert rf["rmse_after"] < 0.35 and res["checked"] is not m


def test_a_refit_that_does_not_hold_up_is_not_taken(trained):
    layout, truth, grid, _, _ = trained
    old = dict(fit.FIT)
    fit.FIT.update(max_nfev=6, refit_nfev=4, burn_in_h=24, refit_jump_factor=1.0)  # any change is too much
    try:
        res = fit.train(layout, grid)
    finally:
        fit.FIT.clear()
        fit.FIT.update(old)
    rf = res["report"]["refit"]
    assert not rf["used"] and "would change by a factor of" in rf["reason"]
    assert res["params"] is res["checked"]
    assert any(w.startswith("Not learned again") for w in res["report"]["warnings"])


def test_robust_residual_is_huber():
    from climate_optimizer.model.fit import robust

    r = np.linspace(-6, 6, 241)
    c = 1.5
    huber = np.where(np.abs(r) <= c, r ** 2 / 2, c * np.abs(r) - c ** 2 / 2)
    assert np.allclose(robust(r, c) ** 2 / 2, huber)
    assert np.all(np.sign(robust(r, c)) == np.sign(r))


def test_stuck_thermometer_is_masked():
    from climate_optimizer.model.dataset import mask_stuck

    T = np.column_stack([20 + 0.01 * np.arange(100), np.full(100, 21.0)])
    T[:10, 1] = np.linspace(20, 20.9, 10)
    M, share = mask_stuck(T, 5, keep_h=1.0, min_h=3.0)
    assert np.isfinite(M[:, 0]).all() and share[0] == 0
    assert np.isfinite(M[:22, 1]).all() and np.isnan(M[22:, 1]).all()  # an hour of the stretch stays
    assert share[1] == pytest.approx(78 / 100)


def test_facades_limit_the_sun():
    from climate_optimizer.model.fit import param_list

    d = default_layout().to_dict()
    for z in d["zones"]:
        if z["id"] == "office":
            z["facades"] = ["N"]
        if z["id"] == "living":
            z["facades"] = ["S", "W"]
    L = Layout.from_dict(json.loads(json.dumps(d)))
    assert Layout.from_dict(L.to_dict()) == L
    P = default_params(L)
    assert P.zones["office"]["sS"] == 0 and P.zones["office"]["sD"] > 0
    assert P.zones["living"]["sE"] == 0 and P.zones["living"]["sS"] > 0
    names = {p.path[-1] for p in param_list(L, P) if p.path[:2] == ("zones", "office")}
    assert "sD" in names and not {"sE", "sS", "sW"} & names
    with pytest.raises(ValueError):
        Layout.from_dict({**d, "zones": [{**d["zones"][0], "facades": ["X"]}] + d["zones"][1:]})


def test_retraining_keeps_physics_as_the_prior():
    """A bad previous model is a start, not a prior: retraining moves away from it."""
    from climate_optimizer.model import fit as F

    layout = default_layout()
    truth = default_params(layout)
    r = synthetic.run(days=6, seed=5, params=truth, realism=False)
    grid = build_grid(parse_rows(json.loads(json.dumps(synthetic.to_export(r)))), layout, synthetic.mapping_for(layout))
    bad = default_params(layout)
    bad.zones["living"]["Cw"] = 60.0
    bad.building["Tnb"] = 15.0
    old = dict(F.FIT)
    F.FIT.update(max_nfev=15, burn_in_h=24)
    try:
        res = F.train(layout, grid, bad)
    finally:
        F.FIT.clear()
        F.FIT.update(old)
    m = res["params"]
    assert m.zones["living"]["Cw"] < 30 and m.building["Tnb"] > 17.5


def test_power_from_an_energy_meter():
    """A cycling load, its meter read now and then: the 5-minute means come out exact,
    a reset leaves its step unknown."""
    from climate_optimizer.model.dataset import counter_power

    rng = np.random.default_rng(2)
    sec = np.arange(0, 3 * 3600)  # three hours, by the second
    p = np.where((sec // 97) % 3 == 0, 1.8, 0.05) + 0.1 * rng.random(len(sec))  # kW, cycling
    e = np.cumsum(p) / 3600.0  # kWh
    reports = np.sort(rng.choice(len(sec), 400, replace=False))
    t = sec[reports] * 1000.0
    v = e[reports].copy()
    v[300:] -= 100.0  # the meter is reset once
    got = counter_power(t, v, 0.0, 300_000.0, 36, 1.0)
    true = p[: 36 * 300].reshape(36, 300).mean(1)
    ok = np.isfinite(got)
    assert ok[1:-1].sum() == 33  # unknown: only the step with the reset (and the ends, outside the reports)
    # each step's ends fall between reports: interpolated there, the energy itself exact
    assert np.abs(got[ok] - true[ok]).max() < 0.2 and abs(got[ok].mean() - true[ok].mean()) < 0.01


def test_grid_takes_power_from_a_meter():
    """The phase given as a kWh meter gives the same kW as its power sensor."""
    layout = default_layout()
    r = synthetic.run(days=2, seed=4, realism=False)
    ex = synthetic.to_export(r)
    rows = ex["stats_5min"]["sensor.phase_l2_leistung"]
    kwh, acc = [], 0.0
    for t, w in rows:  # the meter's reading at the end of each 5-minute mean
        acc += w / 1000 / 12
        kwh.append([t + 300_000, round(acc, 4)])
    ex["history"]["sensor.phase_l2_energie"] = kwh
    ex["meta"]["sensor.phase_l2_energie"] = {"unit": "kWh", "device_class": "energy"}
    m = synthetic.mapping_for(layout)
    p = parse_rows(json.loads(json.dumps(ex)))
    a = build_grid(p, layout, m).phase
    b = build_grid(p, layout, {**m, "phase": "sensor.phase_l2_energie"}).phase
    ok = np.isfinite(a) & np.isfinite(b)
    assert ok.mean() > 0.95 and np.abs(a[ok] - b[ok]).max() < 0.01


def test_start_energy_shows_at_the_starts(trained):
    layout, truth, grid, _, _ = trained
    p = default_params(layout)
    p.plant["Estart"] = 0.0
    _, a = fit.simulate_windows(layout, p, grid, np.array([0]), grid.K - 1)
    p.plant["Estart"] = 0.05
    _, b = fit.simulate_windows(layout, p, grid, np.array([0]), grid.K - 1)
    ac = [u.id for u in layout.ac_units]
    run = np.max([grid.unit_running(u) for u in ac], axis=0)
    starts = np.clip(run[1:] - run[:-1], 0, 1) * (run[:-1] < 0.5)
    extra = (b - a)[0].sum() * grid.dt_h
    assert starts.sum() > 3 and extra == pytest.approx(0.05 * starts[: grid.K - 2].sum(), rel=0.05)


def test_setpoint_power_control_levels():
    """Under setpoint power control the levels are setpoints past the device's own
    reading: training reads them from the proxy's level, else from that gap, and the
    days before with the fan modes then."""
    from climate_optimizer.model.dataset import _ts
    from climate_optimizer.model.synthetic import FAN_MODES

    layout = default_layout()
    r = synthetic.run(days=2, seed=4, realism=False)
    ex = json.loads(json.dumps(synthetic.to_export(r)))
    m = synthetic.mapping_for(layout)
    base = build_grid(parse_rows(ex), layout, m).ac_frac["living"]
    src, prx = m["units"]["living"]["source"], m["units"]["living"]["proxy"]
    rows = ex["history"][src]
    since = _ts(rows[len(rows) // 2][0])
    offs, labels = [1.0, 2.0, 3.0, 4.0], ["+1 K", "+2 K", "+3 K", "+4 K"]
    new, prows = [], []
    for t, st, sp, cur, act, fan in rows:
        if _ts(t) >= since and st in ("heat", "cool"):
            lvl = FAN_MODES.index(fan)
            sp = cur + offs[lvl] + 0.5 if st == "heat" else cur - offs[lvl] - 0.5  # rounded away from the room
            prows.append([t, st, 21.0, 20.0, act, "medium", labels[lvl]])
            fan = "auto"
        new.append([t, st, sp, cur, act, fan])
    ex["history"][src] = new
    unit = {**m["units"]["living"], "power_control": "setpoint", "setpoint_offsets": offs, "power_since": since,
            "fan_modes": labels, "fan_modes_before": FAN_MODES}
    m2 = {**m, "units": {**m["units"], "living": unit}}
    ex["history"][prx] = prows
    got = build_grid(parse_rows(ex), layout, m2).ac_frac["living"]
    assert base.sum() > 5 and np.abs(got - base).max() < 1e-9  # from the proxy's level
    ex["history"][prx] = []
    gap = build_grid(parse_rows(ex), layout, m2).ac_frac["living"]
    assert np.abs(gap - base).max() < 1e-9  # from the gap: 0.5 K past the offset is still that level
    wrong = build_grid(parse_rows(ex), layout, m).ac_frac["living"]  # neither the proxy's level nor the switch known
    assert np.abs(wrong - base).max() > 0.5
    ex["history"][prx] = prows  # back on fan speeds now: the stretch under setpoint control still reads as such
    back = build_grid(parse_rows(ex), layout, m).ac_frac["living"]
    assert np.abs(back - base).max() < 1e-9


def test_heat_is_learned_along_the_setpoint_offsets():
    from climate_optimizer.model.dataset import _sp_offset, offset_weights, regrid_heat
    from climate_optimizer.planner import matching_params

    assert _sp_offset("+2 K") == 2.0 and _sp_offset("+2.5 K low") == 2.5 and _sp_offset("low") is None
    assert offset_weights(3.0, [2.0, 4.0]) == [(0, 0.5), (1, 0.5)]  # between two levels: half each
    assert offset_weights(1.0, [2.0, 4.0]) == [(0, 1.0)] and offset_weights(6.0, [2.0, 4.0]) == [(1, 1.0)]
    assert offset_weights(4.0, [1.0, 2.0, 4.0]) == [(2, 1.0)]
    assert regrid_heat([1.0, 2.0, 3.0], [1, 2, 3], [1.5, 3, 4]) == [1.5, 3.0, 4.0]  # along, and straight on past the end
    layout = default_layout()
    p = default_params(layout)
    p.units["living"]["heat"] = [1.0, 2.0, 3.0, 4.0]
    p.units["living"]["offsets"] = [1.0, 2.0, 3.0, 4.0]
    m = matching_params(p, layout, {"living": [2.0, 4.0, 6.0, 8.0]})
    assert m.units["living"]["heat"] == [2.0, 4.0, 6.0, 8.0] and m.units["living"]["offsets"] == [2.0, 4.0, 6.0, 8.0]
    assert p.units["living"]["heat"] == [1.0, 2.0, 3.0, 4.0]  # the trained model itself is left as it is


def test_metered_loads_come_off_the_phase():
    """A fridge on the outdoor unit's phase with a plug of its own: taken off, the phase is the units again."""
    layout = default_layout()
    r = synthetic.run(days=2, seed=4, realism=False)
    ex = json.loads(json.dumps(synthetic.to_export(r)))
    m = synthetic.mapping_for(layout)
    base = build_grid(parse_rows(ex), layout, m).phase
    rows = ex["stats_5min"][m["phase"]]
    fridge = [[t, 150.0 if (i // 6) % 2 else 0.0] for i, (t, _) in enumerate(rows)]  # W, half an hour on, half off
    ex["stats_5min"][m["phase"]] = [[t, w + f[1]] for (t, w), f in zip(rows, fridge)]
    ex["stats_5min"]["sensor.fridge_power"] = fridge
    ex["meta"]["sensor.fridge_power"] = {"unit": "W", "device_class": "power"}
    with_it = build_grid(parse_rows(ex), layout, m).phase
    off = build_grid(parse_rows(ex), layout, {**m, "phase_subtract": ["sensor.fridge_power"]}).phase
    ok = np.isfinite(base) & np.isfinite(off)
    assert np.abs(with_it[ok] - base[ok]).max() > 0.1 and np.abs(off[ok] - base[ok]).max() < 1e-6


def test_an_outdoor_gap_and_a_room_without_thermometer_do_not_stop_the_model():
    from climate_optimizer.model.fit import simulate_windows
    from climate_optimizer.model.thermal import build, estimate_hidden

    layout = default_layout()
    r = synthetic.run(days=3, seed=4, realism=False)
    ex = json.loads(json.dumps(synthetic.to_export(r)))
    m = synthetic.mapping_for(layout)
    rows = ex["stats_5min"][m["outdoor"]]
    a, b = rows[0][0] + 30 * 3600e3, rows[0][0] + 42 * 3600e3  # twelve hours without the outdoor sensor
    ex["stats_5min"][m["outdoor"]] = [x for x in rows if not a <= x[0] < b]
    m = {**m, "weather": ""}
    hall = m["zones"]["hall"]["thermometer"]
    m["zones"] = {**m["zones"], "hall": {**m["zones"]["hall"], "thermometer": ""}}  # and no thermometer in the hall
    g = build_grid(parse_rows(ex), layout, m)
    assert np.isfinite(g.tout).all()
    gap = (g.t >= a + 4 * 3600e3) & (g.t < b - 1)
    assert not g.valid[gap].any() and g.valid[~gap].mean() > 0.9  # not checked in the gap, the rest is
    p = default_params(layout)
    Tm, Tw = estimate_hidden(build(layout, p), g.T, g.tout, g.sol, g.dt_h)
    assert np.isfinite(Tm).all() and np.isfinite(Tw).all()
    Ta, Pel = simulate_windows(layout, p, g, np.array([0, len(g.t) // 2]), 288)
    assert np.isfinite(Ta).all() and np.isfinite(Pel).all()
    assert hall not in [z.get("thermometer") for z in m["zones"].values()]


def test_a_stopped_thermometer_is_not_checked_against_but_keeps_the_day():
    layout = default_layout()
    r = synthetic.run(days=2, seed=4, realism=False)
    ex = json.loads(json.dumps(synthetic.to_export(r)))
    m = synthetic.mapping_for(layout)
    th = m["zones"]["office"]["thermometer"]
    rows = ex["stats_5min"][th]
    for x in rows[100:200]:  # eight hours of the same reading
        x[1] = rows[100][1]
    g = build_grid(parse_rows(ex), layout, m)
    k = int(np.searchsorted(g.t, rows[150][0]))
    zi = layout.zone_index("office")
    assert np.isnan(g.T[k, zi]) and g.valid[k]  # masked for the check, the day still counts


def _grid_and_hidden(truth, layout, seed=4, days=3):
    from climate_optimizer.model.thermal import build, estimate_hidden

    r = synthetic.run(days=days, seed=seed, realism=False, layout=layout, params=truth)
    g = build_grid(parse_rows(json.loads(json.dumps(synthetic.to_export(r)))), layout, synthetic.mapping_for(layout))
    return g, estimate_hidden(build(layout, default_params(layout)), g.T, g.tout, g.sol, g.dt_h)


def test_the_correction_learns_what_the_model_misses():
    """The living room loses 0.3 kW more than the model knows: run over each past hour with
    what the units really did, the misses lead the correction there; the other rooms stay."""
    from climate_optimizer.model.correction import hour_misses, hour_response, step, with_correction

    layout = default_layout()
    model = default_params(layout)
    g, hidden = _grid_and_hidden(with_correction(model, {"living": -0.3}), layout)
    kw = {z: 0.0 for z in layout.zone_ids}
    r = {z: hour_response(layout, model, z) for z in layout.zone_ids}
    for k1 in range(30 * 12, 60 * 12):
        miss = hour_misses(layout, with_correction(model, kw), g, hidden, k1)
        for z, e in miss.items():
            if e is not None:
                kw[z] = step(kw[z], e, r[z], 0.05, 0.5 ** (5 / 1440), 0.5)
    assert -0.4 < kw["living"] < -0.2
    assert all(abs(kw[z]) < 0.1 for z in ("office", "bedroom", "bath"))


def test_the_correction_stays_put_without_a_model_error():
    """No model error: whatever the units did (the synthetic thermostat, not any plan), nothing to correct."""
    from climate_optimizer.model.correction import hour_misses

    layout = default_layout()
    g, hidden = _grid_and_hidden(default_params(layout), layout, seed=7)
    misses = [e for k1 in range(30 * 12, 48 * 12, 6) for e in hour_misses(layout, default_params(layout), g, hidden, k1).values()
              if e is not None]
    assert misses and abs(float(np.mean(misses))) < 0.05


def test_no_correction_over_an_hour_with_a_window_open():
    from climate_optimizer.model.correction import hour_misses

    layout = default_layout()
    g, hidden = _grid_and_hidden(default_params(layout), layout)
    g.open[30 * 12 - 3, 0] = 1.0
    assert hour_misses(layout, default_params(layout), g, hidden, 30 * 12) == {}


def test_times_not_to_train_on_are_left_out():
    from climate_optimizer.model.dataset import exclude_periods
    from climate_optimizer.model.fit import split_days

    layout = default_layout()
    g, _ = _grid_and_hidden(default_params(layout), layout, days=4)
    days_before = split_days(g)[0] + split_days(g)[1]
    a = float(g.t[0] + 30 * 3.6e6)  # the second day, from 06:00 (or so) for half a day
    hours = exclude_periods(g, [(a, a + 12 * 3.6e6, "gas heating")], after_h=6)
    assert hours == pytest.approx(18, abs=0.2)
    assert not g.valid[(g.t >= a) & (g.t < a + 18 * 3.6e6 - 1)].any()
    assert "gas heating" in g.notes[-1]
    days_after = split_days(g)[0] + split_days(g)[1]
    assert len(days_after) < len(days_before)


def test_outdoor_from_the_units_thermometer_and_the_sunny_one():
    """The unit's reads 1 K warm while it runs; the balcony's 3 K per kW/m² of sun on the south
    facade. Learned from where both read, the outside comes out right either way."""
    from climate_optimizer.model.outdoor import blend, fit, fresh_steps

    rng = np.random.default_rng(3)
    K = 288 * 3
    h = (np.arange(K) * 5 / 60) % 24
    true = 2.0 + 3.0 * np.sin((h - 9) / 24 * 2 * np.pi)
    south = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 0.6  # kW/m², daytime
    sol = np.column_stack([0.1 * south, 0.0 * south, south, 0.0 * south])
    balcony = true + 3.0 * south + rng.normal(0, 0.1, K)
    running = (np.arange(K) // 6) % 3 == 0  # half an hour on, an hour off
    unit = np.where(running, true + 1.0 + rng.normal(0, 0.1, K), np.nan)
    fresh = fresh_steps(running)
    f = fit(balcony, unit, fresh, sol)
    assert f["offset"] == pytest.approx(1.0, abs=0.1)
    assert f["sun"][2] + 0.1 * f["sun"][0] == pytest.approx(3.0, abs=0.3)
    out = blend(balcony, unit, fresh, sol, f)
    assert np.abs(out - true).mean() < 0.15 and np.abs(balcony - true).mean() > 0.5
    # too little of it: the balcony's as it is
    assert fit(balcony, unit, fresh & (np.arange(K) < 20), sol) is None
    assert blend(balcony, unit, fresh, sol, None) is balcony


def test_the_grid_takes_the_outdoor_units_thermometer():
    layout = default_layout()
    r = synthetic.run(days=3, seed=5, realism=False, layout=layout, params=default_params(layout))
    ex = json.loads(json.dumps(synthetic.to_export(r)))
    m = synthetic.mapping_for(layout)
    g0 = build_grid(parse_rows(ex), layout, m)
    # the unit's thermometer: 1 K warm, and only while some AC unit runs
    run = np.max([f.sum(axis=(1, 2)) for f in g0.ac_frac.values()], axis=0) > 0.5
    ex["stats_5min"]["sensor.aussen_klima"] = [[int(t), round(float(v) + 1.0, 2)] for t, v, on in zip(g0.t, g0.tout, run) if on]
    g1 = build_grid(parse_rows(ex), layout, {**m, "outdoor_unit": "sensor.aussen_klima"})
    assert g1.outdoor_fit and g1.outdoor_fit["offset"] == pytest.approx(1.0, abs=0.15)
    assert np.nanmean(np.abs(g1.tout - g0.tout)) < 0.2


def test_defrosts_are_found_in_the_phase():
    from climate_optimizer.model.defrost import detect, summary

    n = 300
    t = np.arange(n) * 60_000.0
    kw = np.full(n, 2.2)
    run = np.ones(n, bool)
    kw[50:58] = 0.5  # a defrost: eight minutes at a fraction
    kw[120:122] = 0.4  # and a short one
    kw[200:240] = 0.3  # forty minutes low: the room was warm enough, not a defrost
    run[260:] = False  # the units stopped: nothing to find
    kw[262:270] = 0.1
    tout = np.full(n, -1.5)
    ev = detect(t, kw, run, tout)
    assert [(e["start"] // 60_000, e["minutes"]) for e in ev] == [(50, 8), (120, 2)]
    assert ev[0]["ran_min"] == 50 and ev[1]["ran_min"] == 120 - 58 and ev[0]["tout"] == -1.5
    b, = summary(ev, run, tout)
    assert b["count"] == 2 and b["from"] == -2.0 and b["running_h"] == pytest.approx(260 / 60, abs=0.1)


def test_defrosts_right_after_a_stop():
    """As seen on 2.12. at 9:11: the phase falls with the compressor, rises to 0.7 kW, falls to rest.
    Not: a plain stop, a stop that tails off, a unit that runs on after its proxy said off, another
    load that stays on the phase."""
    from climate_optimizer.model.defrost import detect, detect_after_stop, summary

    after = {
        "defrost": [0.137, 0.278, 0.701, 0.361, 0.069, 0.044, 0.019],
        "plain": [0.066, 0.039, 0.028, 0.017],
        "tails off": [0.6, 0.35, 0.22, 0.05, 0.02],
        "runs on": [1.417, 1.87, 1.8, 0.238, 0.083, 0.026],
        "other load": [2.74, 2.86, 3.12, 2.72, 2.72, 2.72],
        "small defrost": [0.139, 0.275, 0.297, 0.026, 0.019],
    }
    t, kw, run, starts = [], [], [], {}
    for name, tail in after.items():
        k0 = len(kw)
        kw += [1.76] * 40 + [0.69] + tail
        run += [True] * 41 + [False] * len(tail)
        rest = tail[-1] if name != "other load" else 2.72
        kw += [rest] * (25 - len(tail))
        run += [False] * (25 - len(tail))
        starts[k0 + 41] = name
    kw = np.array(kw)
    run = np.array(run)
    t = np.arange(len(kw)) * 60_000.0
    run[41 + 3] = True  # the proxy said heating a minute, nothing drawn: still a stop before it
    kw[20] = 0.5  # a defrost in the first run, eight minutes
    kw[21:28] = 0.5
    tout = np.full(len(t), 3.0)
    ev = detect(t, kw, run, tout)
    assert [e["start"] // 60_000 for e in ev] == [20]
    st = detect_after_stop(t, kw, run, tout, events=ev)
    assert [starts[e["start"] // 60_000] for e in st] == ["defrost", "small defrost"]
    assert st[0]["kind"] == "stop" and st[0]["peak_kw"] == 0.701 and st[0]["low_kw"] == 0.137
    assert st[0]["ran_min"] == 41 - 28 and st[1]["ran_min"] == 41  # since the defrost in the run ended
    assert st[0]["minutes"] == 4  # back at rest four minutes after the stop
    b, = summary(ev + st, run, tout)
    assert b["count"] == 3 and b["after_stop"] == 2 and b["minutes"] == 8  # how long: the one in the run


def test_defrosts_with_another_load_on_the_phase():
    """As seen on 9.12. at 9:41 with the car charging: the phase fell from 4.5 to 2.8 kW, not to a
    fraction, and the outdoor unit's thermometer warmed from -1 to 0 °C. Counted where it warmed; a
    unit easing off by as much, with the thermometer still, is not; nor a fall to a fraction then."""
    from climate_optimizer.model.defrost import detect, detect_after_stop, warmed

    n = 200
    t = np.arange(n) * 60_000.0
    run = np.ones(n, bool)
    kw = np.full(n, 4.5)
    unit = np.full(n, -1.0)
    unit[[5, 120]] = -2.0  # it reads something else now and then: live
    kw[40:48] = [2.8, 2.9, 3.2, 3.4, 2.8, 3.0, 3.4, 3.8]  # a defrost with the car on
    unit[41:47] = 0.0
    kw[100:106] = 3.6  # easing off by as much: the thermometer stays put
    kw[150:156] = 0.5  # to a fraction, the thermometer still: easing off far
    # still climbing from a start: the ten minutes before were not steady, though it dips and warms;
    # nor found a few minutes on, from inside that dip
    run[52:60], kw[52:60] = False, 0.1
    kw[60:70] = [1.0, 1.6, 2.4, 3.2, 4.0, 4.5, 4.6, 4.6, 4.5, 4.6]
    kw[70:75] = 3.4
    unit[70:74] = 0.5
    ev = detect(t, kw, run, None, unit)
    assert [(e["start"] // 60_000, e["minutes"], e["loaded"], e["warmed"]) for e in ev] == [(40, 8, True, True)]
    assert [e["start"] // 60_000 for e in detect(t, kw, run)] == [150]  # without the thermometer: the fraction alone
    assert warmed(np.full(n, -1.0), 40, 48) is None  # the same reading all along: it cannot say
    assert warmed(None, 40, 48) is None
    # after a stop, with the car on through it: the bump over the rest
    kw2 = np.r_[np.full(40, 4.97), [2.74, 2.86, 3.13, 2.72], np.full(30, 2.73)]
    run2 = np.r_[np.ones(40, bool), np.zeros(34, bool)]
    t2 = np.arange(len(kw2)) * 60_000.0
    st = detect_after_stop(t2, kw2, run2)
    assert [(e["start"] // 60_000, e["rest_kw"]) for e in st] == [(40, 2.73)]


def test_frost_grows_in_the_damp_cold_and_melts_in_the_warm():
    """Frost grows only where the coil is below 0 °C, the faster the damper the air; off above 0 °C it
    melts; where it reaches 1 the unit defrosts, and grows again from 0."""
    from climate_optimizer.model import frost

    p = dict(frost.DEFAULT)
    e = lambda t, rh: frost.vapour(t, rh)
    assert frost.growth(6.0, e(6.0, 0.9), p["coil_dk"]) == 0  # the coil above freezing
    assert frost.growth(2.0, e(2.0, 0.95), 5.0) > frost.growth(2.0, e(2.0, 0.7), 5.0) > 0
    assert frost.vapour(10.0, 85) == pytest.approx(frost.vapour(10.0, 0.85))  # % or a share
    assert frost.vapour(10.0, np.nan) == pytest.approx(0.85 * frost.esat_water(10.0))  # none known: usual
    m = frost.running_minutes_to_defrost(p, 2.0)
    assert 30 < m < 90 and frost.running_minutes_to_defrost(p, 8.0) is None
    # an hour of 15-minute steps running at 2 °C from clear: one defrost, where it reaches 1
    level, hits = frost.run_on(p, 0.0, np.ones(8), np.full(8, 2.0), e(np.full(8, 2.0), 0.85), 15.0, defrost_min=8.0)
    (k, f), *_ = hits
    assert k * 15 + f * 15 == pytest.approx(m, abs=0.01) and level[k] < 0.2
    # off at 5 °C: what there was melts away; at -3 °C it stays
    off, _ = frost.run_on(p, 0.6, np.zeros(4), np.full(4, 5.0), e(np.full(4, 5.0), 0.85), 15.0)
    cold, _ = frost.run_on(p, 0.6, np.zeros(4), np.full(4, -3.0), e(np.full(4, -3.0), 0.85), 15.0)
    assert off[-1] == 0 and cold[-1] == pytest.approx(0.6)


def test_the_frost_model_is_learned_from_the_defrosts_found():
    """Defrosts that came after so much frost as some coil and rate say are found again from their
    times alone; with too few found, the usual values."""
    from climate_optimizer.model import frost

    true = {**frost.DEFAULT, "coil_dk": 7.0, "rate": 0.02, "melt": 0.01}
    rng = np.random.default_rng(3)
    n = 14 * 1440
    minute = np.arange(n)
    tout = 2.0 + 4.0 * np.sin(minute / 1440 * 2 * np.pi) + rng.normal(0, 0.3, n)
    running = ((minute % 1440) < 600) | ((minute % 1440) > 1200)  # nights and mornings
    e_air = frost.vapour(tout, 0.8 + 0.1 * np.sin(minute / 700))
    g = true["rate"] * frost.growth(tout, e_air, true["coil_dk"])
    F, events = 0.0, []
    for k in range(n):
        if running[k]:
            F += g[k]
            if F >= 1.0:
                events.append(k)
                F = 0.0
        else:
            F = max(0.0, F - true["melt"] * max(tout[k], 0.0))
    assert len(events) > 40
    p = frost.fit(running, tout, e_air, events)
    assert p["fitted"] and p["coil_dk"] == pytest.approx(7.0, abs=1.0) and p["rate"] == pytest.approx(0.02, rel=0.25)
    assert frost.fit(running, tout, e_air, events[:3])["fitted"] is False
    # where the phase was not read by the minute, nothing is scored, and the frost starts again from 0
    known = np.ones(n, bool)
    known[: n // 2] = False
    assert frost.fit(running, tout, e_air, events, known=known)["events"] < len(events) // 2 + 2


def test_a_stop_after_a_run_with_no_defrost_in_it_counts_against_frost_there():
    """Cold nights defrost; mild afternoons (4.6 °C) run five hours without one and end in a stop
    that clears the coil. A coil far below the air would have frosted those afternoons over: that
    counts against it, though the stop clears the frost."""
    from climate_optimizer.model import frost

    true = {**frost.DEFAULT, "coil_dk": 4.0, "rate": 0.02, "melt": 0.03}
    rng = np.random.default_rng(5)
    n = 12 * 1440
    m = np.arange(n) % 1440
    cold, mild = m < 480, (m >= 720) & (m < 1020)
    running = cold | mild
    tout = np.where(cold, -2.0, np.where(mild, 4.6, 8.0)) + rng.normal(0, 0.2, n)
    e_air = frost.vapour(tout, 0.9)
    g = true["rate"] * frost.growth(tout, e_air, true["coil_dk"])
    F, events, stops = 0.0, [], []
    for k in range(n):
        if running[k]:
            F += g[k]
            if F >= 1.0:
                events.append(k)
                F = 0.0
        else:
            if m[k] == 1020:
                stops.append(k)
                F = 0.0
            F = max(0.0, F - true["melt"] * max(tout[k], 0.0))
    assert not any(mild[k] for k in events) and len(stops) == 12
    p = frost.fit(running, tout, e_air, events, stops)
    assert p["coil_dk"] == pytest.approx(4.0, abs=0.5) and p["rate"] == pytest.approx(0.02, rel=0.1)
    # the coil the nights alone would leave (7 K) frosts the afternoons over
    afternoons = frost.replay({**p, "coil_dk": 7.0}, running, tout, e_air, events + stops)[mild]
    assert afternoons.max() > 1


def test_room_size_and_rated_capacity_set_where_training_starts():
    """A room's size gives its heat stores, a unit's rated capacity its top level; the priors keep
    nearer to them. A layout without them stays as it was."""
    from climate_optimizer.model.fit import param_list
    from climate_optimizer.model.layout import Layout, default_layout, default_params

    d = default_layout().to_dict()
    assert Layout.from_dict(d).to_dict() == d
    assert not {"area_m2", "height_m", "rated_kw"} & {k for x in d["zones"] + d["units"] for k in x}
    plain = default_params(Layout.from_dict(d))
    zones = {z["id"]: z for z in d["zones"]}
    zones["living"].update(area_m2=30, height_m="3.2")
    zones["bedroom"].update(area_m2=14, height_m="")
    next(u for u in d["units"] if u["id"] == "living")["rated_kw"] = 3.5
    lay = Layout.from_dict(d)
    assert lay.to_dict() == Layout.from_dict(lay.to_dict()).to_dict()
    p = default_params(lay)
    z = {x.id: x for x in lay.zones}
    assert z["bedroom"].height_m is None and z["bedroom"].volume_m3 == 35
    assert p.zones["bedroom"]["Ca"] == pytest.approx(plain.zones["office"]["Ca"], rel=0.02)  # 14 m²: as a typical room
    assert p.zones["living"]["Ca"] > 2.5 * p.zones["bedroom"]["Ca"]
    assert p.zones["living"]["Cm"] == pytest.approx(30 / 14 * p.zones["bedroom"]["Cm"])
    assert p.zones["living"]["Hwo"] == plain.zones["living"]["Hwo"]  # losses outside: as they were
    assert p.zones["office"] == plain.zones["office"]
    assert p.units["living"]["heat"][-1] == 3.5 and p.units["living"]["heat"][0] == pytest.approx(0.35 * 3.5, abs=1e-3)
    assert p.units["office"] == plain.units["office"]
    pl = {x.path: x for x in param_list(lay, p)}
    assert pl[("zones", "living", "Ca")].sigma < pl[("zones", "office", "Ca")].sigma
    assert pl[("zones", "living", "Cw")].sigma == pl[("zones", "office", "Cw")].sigma
    assert pl[("units", "living", "heat", 3)].measured < pl[("units", "office", "heat", 3)].measured
    for bad in ({"area_m2": -3}, {"area_m2": "big"}, {"height_m": 40}):
        dd = Layout.from_dict(d).to_dict()
        dd["zones"][0].update(bad)
        with pytest.raises(ValueError):
            Layout.from_dict(dd)


def test_a_window_new_to_a_room_lets_heat_out():
    """The bath (a heater room) given a window sensor: a window that lets heat out before training,
    and the training starts there, not from the 0 a model trained without it has."""
    import dataclasses

    from climate_optimizer.model.fit import _merged
    from climate_optimizer.model.layout import SMALL_WINDOW_HW, default_layout, default_params
    from climate_optimizer.planner import matching_params

    L0 = default_layout()
    L = dataclasses.replace(L0, zones=tuple(dataclasses.replace(z, windows=True) if z.id == "bath" else z for z in L0.zones))
    assert default_params(L0).zones["bath"]["Hw"] == 0.0
    assert default_params(L).zones["bath"]["Hw"] == SMALL_WINDOW_HW
    trained = default_params(L0)
    trained.zones["bath"]["Hw"] = 0.0
    trained.zones["bath"]["Ca"] = 0.3
    assert _merged(default_params(L), trained).zones["bath"]["Hw"] == SMALL_WINDOW_HW
    m = matching_params(trained, L)
    assert m.zones["bath"]["Hw"] == SMALL_WINDOW_HW and m.zones["bath"]["Ca"] == 0.3
    trained.zones["bath"]["Hw"] = 0.04  # learned with it: kept
    assert matching_params(trained, L).zones["bath"]["Hw"] == 0.04


def test_the_outdoor_unit_capacity_from_its_datasheet():
    """Given, the most heat the outdoor unit makes is its datasheet's, kept over a trained 7 kW, and the
    units together get no more than that (less in the cold); not given, 7 kW."""
    import dataclasses

    from climate_optimizer.model.layout import Layout, default_layout, default_params
    from climate_optimizer.model.thermal import capacity_factor, outdoor_unit
    from climate_optimizer.planner import matching_params

    L = dataclasses.replace(default_layout(), outdoor_kw=5.5)
    d = L.to_dict()
    assert d["outdoor_kw"] == 5.5 and Layout.from_dict(d).outdoor_kw == 5.5
    assert "outdoor_kw" not in default_layout().to_dict()
    with pytest.raises(ValueError):
        Layout.from_dict({**d, "outdoor_kw": 80})
    assert default_params(L).plant["Qmax"] == 5.5 and default_params(default_layout()).plant["Qmax"] == 7.0
    trained = default_params(default_layout())
    assert matching_params(trained, L).plant["Qmax"] == 5.5
    p = default_params(L)
    q = np.array([[3.0, 3.0, 4.0], [1.0, 1.0, 1.0]])
    tout = np.array([-3.0, -3.0])
    qd, _ = outdoor_unit(p, q, np.full(q.shape, 21.0), tout, np.ones(2), 5.5)
    cap = 5.5 * float(capacity_factor(p, -3.0))
    assert abs(qd[0].sum() - cap) < 1e-9 and np.allclose(qd[0] / q[0], qd[0, 0] / q[0, 0])
    assert np.allclose(qd[1], q[1])  # under the limit: as asked
    qd7, _ = outdoor_unit(p, q, np.full(q.shape, 21.0), tout, np.ones(2))
    assert qd7[0].sum() > cap  # without it, as before
