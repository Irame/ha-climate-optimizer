import dataclasses
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from climate_optimizer import mpc
from climate_optimizer.comfort import ComfortFunction, Side, default_functions
from climate_optimizer.model.layout import default_layout, default_params
from climate_optimizer.model.thermal import DIST, build

TZ = ZoneInfo("Europe/Berlin")
MIN = 60_000


def ms(*a):
    return int(datetime(*a, tzinfo=TZ).timestamp() * 1000)


def steady_x0(params, layout, Ta, tout):
    Tm, Tw = [], []
    for z, ta in zip(layout.zone_ids, Ta):
        p = params.zones[z]
        M = np.array([[-(p["Ham"] + p["Hmw"]), p["Hmw"]], [p["Hmw"], -(p["Hmw"] + p["Hwo"] + p["Hwn"])]])
        tm, tw = np.linalg.solve(M, -np.array([p["Ham"] * ta, p["Hwo"] * tout + p["Hwn"] * 20.0]))
        Tm.append(tm)
        Tw.append(tw)
    return np.array(list(Ta) + Tm + Tw)


def problem(price_fn, tout=2.0, Ta=(20.5, 19.0, 20.5, 21.5, 19.5), settings=None, functions=None, units=None,
            comfort=None, t0=None, layout=None):
    L = layout or default_layout()
    P = default_params(L)
    S = build(L, P)
    st = settings or mpc.Settings()
    t0 = t0 or ms(2026, 1, 14, 13, 2)
    day0 = ms(2026, 1, 14)
    iv = [(day0 + i * 900_000, day0 + (i + 1) * 900_000, float(price_fn((i % 96) / 4))) for i in range(2 * 96)]
    t = mpc.step_grid(t0, iv[-1][1], st)
    N = len(t) - 1
    dist = np.zeros((N, len(DIST)))
    dist[:, DIST.index("tout")] = tout
    dist[:, DIST.index("one")] = 1.0
    comfort = comfort or {"office": 21.0, "bedroom": 19.0, "living": 21.5, "bath": 22.0}
    fns = functions or {z: default_functions()[0] for z in comfort}
    units = units or [mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1)) for u in L.units]
    return mpc.Problem(S, t, dist, np.zeros((N, S.nw)), mpc.price_steps(t, iv), steady_x0(P, L, Ta, tout),
                       {z: np.full(N, v) for z, v in comfort.items()}, {z: [fns[z]] * N for z in comfort}, units, st)


def test_step_grid():
    s = mpc.Settings()
    t0 = ms(2026, 1, 14, 13, 2, 30)
    t = mpc.step_grid(t0, ms(2026, 1, 16), s)
    d = np.diff(t) / MIN
    assert t[0] == t0 and t[1] == ms(2026, 1, 14, 13, 5)
    assert np.all(t[1:] % (5 * MIN) == 0)
    assert set(d[1:24]) == {5}
    assert 15 in d and d[-1] <= 30
    assert (t[-1] - t0) / 3.6e6 == pytest.approx(34.96, abs=0.01)  # prices end, under 36 h
    t = mpc.step_grid(t0, ms(2026, 1, 14, 18), s)
    assert (t[-1] - t0) / 3.6e6 >= 12  # never shorter than the minimum horizon
    # just before a 5-minute mark the first step runs to the next one
    t = mpc.step_grid(ms(2026, 1, 14, 13, 4, 30), ms(2026, 1, 16), s)
    assert (t[1] - t[0]) / MIN == 5.5


def test_price_steps_fill_with_yesterday():
    day0 = ms(2026, 1, 14)
    iv = [(day0 + h * 3_600_000, day0 + (h + 1) * 3_600_000, 0.2 + 0.01 * h) for h in range(24)]
    t = np.array([day0 + 10 * 3_600_000, day0 + 11 * 3_600_000, day0 + 34 * 3_600_000, day0 + 35 * 3_600_000], dtype=np.int64)
    p = mpc.price_steps(t, iv)
    assert p[0] == pytest.approx(0.30)
    assert p[2] == pytest.approx(0.30)  # tomorrow 10:00 = today 10:00


def test_preheats_before_the_expensive_evening():
    # cheap until 15:00, very expensive 16-21
    cheap = problem(lambda h: 0.15 if h < 15 else 0.60 if h < 21 else 0.30)
    flat = problem(lambda h: 0.30)
    pc = mpc.solve(cheap)
    pf = mpc.solve(flat)
    assert pc.status == "optimal" and pc.mode == "heat"
    k15 = int(np.searchsorted(pc.t, ms(2026, 1, 14, 15)))
    k18 = int(np.searchsorted(pc.t, ms(2026, 1, 14, 18)))
    # warmer at 15:00 than with flat prices, and heats less in the evening
    assert pc.temp["living"][k15] > pf.temp["living"][k15] + 0.3
    evening = lambda p: sum(float(np.sum(p.heat[u][k15:k18] * np.diff(p.t)[k15:k18])) for u in p.heat)
    assert evening(pc) < evening(pf)
    assert pc.seconds < 15


def test_the_plan_says_how_efficient_the_outdoor_unit_runs():
    """Where an AC unit runs, the plan's COP is its heat over what the outdoor unit draws for it
    (the heater's electricity not in it); NaN where none runs. At a fixed heat the COP rises
    with the outside temperature, and the heat drawn at is the model's own."""
    from climate_optimizer.model.thermal import plant_base

    pl = mpc.solve(problem(lambda h: 0.15 if h < 15 else 0.60 if h < 21 else 0.30))
    acs = [u for u in pl.heat if u != "bath"]
    q = np.sum([np.abs(pl.heat[u]) for u in acs], axis=0)
    run = q > 0.05
    assert run.any() and (~run).any()
    assert np.isnan(pl.cop[~run]).all() and np.isfinite(pl.cop[run]).all()
    P = default_params(default_layout())
    sh = np.max([pl.share[u] for u in acs], axis=0)
    assert (pl.cop[run] < q[run] / (plant_base(P) * sh[run] * 0.999)).all()  # the base at least is drawn while running
    assert pl.to_dict()["cop"][int(np.flatnonzero(~run)[0])] is None
    ref = mpc.reference_cop(P, "heat", np.array([-5.0, 0.0, 7.0, 12.0]), mpc.reference_heat(P))
    assert (np.diff(ref) > 0).all() and 1.5 < ref[2] < 6
    lv = sorted(v for u in P.units.values() for v in (u.get("heat") or []) if v > 0)
    assert mpc.reference_heat(P) == max(0.5, round(float(np.median(lv)) * 2) / 2)


def test_lockout_and_min_run():
    # the indoor units' minimum run as the outdoor unit's: the office itself has to keep running
    pr = problem(lambda h: 0.3, Ta=(19.0, 17.0, 19.0, 21.0, 19.0), settings=mpc.Settings(indoor_min_run_min=15.0))
    N = pr.N
    allowed = np.ones(N, bool)
    allowed[:24] = False  # bedroom must not run for two hours
    pr.units[1].allowed = allowed
    pr.units[0].on, pr.units[0].since_min = True, 3.0  # office just started
    plan = mpc.solve(pr)
    assert not plan.on["bedroom"][:24].any()
    assert plan.on["office"][:2].all()  # must keep running for its minimum run time
    assert plan.on["bedroom"][24:40].any()  # catches up once allowed


def test_min_off_respected():
    pr = problem(lambda h: 0.3, Ta=(18.0, 19.0, 21.0, 21.5, 19.5))
    pr.units[0].on, pr.units[0].since_min = False, 2.0  # office stopped two minutes ago
    plan = mpc.solve(pr)
    starts = (plan.t[:-1] - plan.t[0]) / MIN
    assert not plan.on["office"][starts < 8].any()
    assert plan.on["office"][(starts >= 8) & (starts < 30)].any()


def test_shared_capacity():
    pr = problem(lambda h: 0.3, tout=-8.0, Ta=(17.0, 17.0, 17.0, 21.0, 18.0))
    plan = mpc.solve(pr)
    total = sum(plan.heat[u] for u in ("office", "bedroom", "living"))
    capf = np.clip(1 - 0.02 * (7 - (-8.0)), 0.4, 1.2)
    assert total.max() <= 7.0 * capf + 1e-6


def test_cooling_when_too_warm():
    pr = problem(lambda h: 0.3, tout=30.0, Ta=(26.0, 26.0, 26.0, 24.0, 25.0),
                 comfort={"office": 23.0, "bedroom": 22.0, "living": 23.0, "bath": 22.0})
    plan = mpc.solve(pr)
    assert plan.mode == "cool"
    assert (plan.heat["living"][:12] < 0).any()
    assert not (plan.heat["office"] > 0).any()
    assert plan.temp["living"][24] < 26.0


def test_relaxed_function_saves_money():
    strict = default_functions()[2]
    relaxed = default_functions()[1]
    zones = ["office", "bedroom", "living", "bath"]
    a = mpc.solve(problem(lambda h: 0.3, functions={z: strict for z in zones}))
    b = mpc.solve(problem(lambda h: 0.3, functions={z: relaxed for z in zones}))
    assert b.cost["energy"] < a.cost["energy"]
    assert b.temp["living"][-1] < a.temp["living"][-1]


def test_hard_limit_holds_even_when_expensive():
    f = ComfortFunction("x", "x", below=Side(deadband=0.5, linear=0.001, limit=1.0), above=Side(deadband=2))
    zones = ["office", "bedroom", "living", "bath"]
    plan = mpc.solve(problem(lambda h: 2.0, Ta=(21.0, 19.0, 21.5, 22.0, 20.0), functions={z: f for z in zones}))
    assert plan.temp["office"][1:].min() >= 21.0 - 1.0 - 0.05


def test_window_open_input_cools_the_room():
    pr = problem(lambda h: 0.3)
    T0 = mpc.free_run(pr)
    pr.window[:2, 0] = 1.0  # office window open for the first steps
    T1 = mpc.free_run(pr)
    assert T1[3, 0] < T0[3, 0] - 0.1


def airing_for(pr, starts, per_group=None, gap_h=4.0):
    """Ten-minute airings at the given starts (ms), grouped by day."""
    L = pr.sys.layout
    days = {}
    for i, s in enumerate(starts):
        days.setdefault(datetime.fromtimestamp(s / 1000, TZ).date(), []).append(i)
    groups = [(idx, (per_group or {}).get(d, 1)) for d, idx in sorted(days.items())]
    return mpc.Airing(cand=[(s, s + 10 * MIN) for s in starts], groups=groups, min_gap_ms=gap_h * 3.6e6,
                      tref={z: pr.comfort[z] for z in L.window_zones})


def half_hours(a, b):
    return list(range(a, b + 1, 30 * MIN))


def test_airing_goes_where_it_costs_least():
    pr = problem(lambda h: 0.3)
    tout = pr.dist[:, DIST.index("tout")]
    mid = pr.t[:-1]
    tout[(mid >= ms(2026, 1, 14, 15)) & (mid < ms(2026, 1, 14, 16))] = 12.0  # a mild hour today
    starts = half_hours(ms(2026, 1, 14, 13, 30), ms(2026, 1, 14, 21, 30)) + half_hours(ms(2026, 1, 15, 7), ms(2026, 1, 15, 21, 30))
    pr.airing = airing_for(pr, starts)
    plan = mpc.solve(pr)
    assert len(plan.airing) == 2  # one each day
    today = plan.airing[0]
    assert ms(2026, 1, 14, 15) <= today[0] and today[1] <= ms(2026, 1, 14, 16)
    assert plan.airing_cost and plan.airing_cost > 0
    # the units where the windows are stay off while they are open
    for a, b in plan.airing:
        k = int(np.searchsorted(plan.t, a, side="right")) - 1
        for u in pr.units:
            if u.zone in pr.sys.layout.window_zones:
                assert plan.share[u.id][k] < 1.0
    # and it is cheaper there than at the coldest time
    pr.airing = airing_for(pr, [ms(2026, 1, 14, 19), ms(2026, 1, 15, 12)])
    forced = mpc.solve(pr)
    assert forced.airing_cost > plan.airing_cost


def bath_with_window():
    L = default_layout()
    return dataclasses.replace(L, zones=tuple(dataclasses.replace(z, windows=True) if z.id == "bath" else z for z in L.zones))


def test_a_room_left_out_of_the_airing_keeps_its_heater():
    """The bath with a window sensor: aired with the others, its heater is held off and its window
    lets the heat out; left out (no tref for it), neither."""
    L = bath_with_window()
    pr = problem(lambda h: 0.3, layout=L)
    a = ms(2026, 1, 14, 14, 30)  # two five-minute steps
    pr.airing = mpc.Airing(cand=[(a, a + 10 * MIN)], groups=[([0], 1)], min_gap_ms=4 * 3.6e6,
                           tref={z: pr.comfort[z] for z in L.window_zones})
    k = int(np.searchsorted(pr.t, a, side="right")) - 1
    both = mpc.solve(pr)
    assert both.airing and both.share["bath"][k] < 1e-6 and both.share["bath"][k + 1] < 1e-6
    pr.airing = dataclasses.replace(pr.airing, tref={z: pr.comfort[z] for z in L.window_zones if z != "bath"})
    apart = mpc.solve(pr)
    assert apart.airing
    k2 = int(np.searchsorted(pr.t, a + 10 * MIN, side="right"))
    assert apart.temp["bath"][k2] > both.temp["bath"][k2] + 0.3
    # the other window rooms' units stay off either way
    for u in pr.units:
        if u.kind == "ac":
            assert apart.share[u.id][k] < 1e-6


def test_the_outdoor_unit_makes_no_more_than_its_datasheet_says():
    """All rooms cold, each AC unit could make 3 or 4 kW: together no more than the outdoor unit's
    4 kW at +7 °C, less at 2 °C outside."""
    from climate_optimizer.model.thermal import capacity_factor

    L = dataclasses.replace(default_layout(), outdoor_kw=4.0)
    pr = problem(lambda h: 0.2, Ta=(16.0, 15.0, 16.0, 21.5, 16.0), layout=L)
    assert pr.sys.params.plant["Qmax"] == 4.0
    plan = mpc.solve(pr)
    acs = [u.id for u in L.ac_units]
    tot = np.sum([plan.heat[u] for u in acs], axis=0)
    cap = 4.0 * float(capacity_factor(pr.sys.params, 2.0))
    assert tot.max() <= cap + 1e-6
    assert tot[:12].max() > cap - 0.3  # and it is asked for all of it, the rooms being cold


def test_airing_that_cannot_fit_is_left_out():
    pr = problem(lambda h: 0.3)
    s = [ms(2026, 1, 14, 14), ms(2026, 1, 14, 15)]
    pr.airing = airing_for(pr, s, per_group={datetime(2026, 1, 14).date(): 2})  # an hour apart, not four
    plan = mpc.solve(pr)
    assert plan.airing == [] and plan.airing_cost is None


def test_a_run_keeps_the_heater_on_whatever_the_room():
    """Asked to run for 15 minutes: on, though the bathroom is warm, electricity dear,
    and the heater only just stopped (its minimum pause)."""
    L = default_layout()
    base = problem(lambda h: 0.9, Ta=(20.5, 19.0, 20.5, 24.5, 19.5))
    N = base.N
    units = []
    for u in L.units:
        spec = mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1))
        if u.id == "bath":
            spec.since_min = 2.0  # stopped two minutes ago
            f = np.clip((np.minimum(base.t[1:], base.t[0] + 15 * MIN) - base.t[:-1]) / np.diff(base.t), 0, 1)
            spec.forced = f
        units.append(spec)
    free = mpc.solve(base)
    assert free.share["bath"][0] < 0.5  # warm and dear: left off
    base.units = units
    plan = mpc.solve(base)
    inside = base.t[1:] <= base.t[0] + 15 * MIN  # the steps the run covers whole
    assert inside.sum() >= 3 and np.all(plan.share["bath"][inside] > 0.99)
    assert plan.heat["bath"][0] > 0


def test_heaters_have_their_own_short_cycle_times():
    """A heater may switch back on a minute after it stopped; an AC unit waits its pause."""
    L = default_layout()
    base = problem(lambda h: 0.3, Ta=(18.0, 17.0, 18.0, 19.0, 18.0))
    units = []
    for u in L.units:
        spec = mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1), since_min=2.0)  # both stopped 2 min ago
        units.append(spec)
    base.units = units
    plan = mpc.solve(base)
    assert plan.share["bath"][0] > 0.99  # cold, and a heater need not wait
    assert all(plan.share[u.id][0] < 0.01 for u in L.ac_units)  # the compressor waits its 10 minutes
    s = base.settings
    runs = lambda a: sum(float(a[k] > 0.5 and (k == 0 or a[k - 1] < 0.5)) for k in range(base.N))
    outdoor = np.max([plan.share[u.id] for u in L.ac_units], axis=0)
    lag = plan.cost["starts"] - s.start_cost * runs(outdoor) - s.indoor_start_cost * sum(runs(plan.share[u.id]) for u in L.ac_units)
    # the starts: the outdoor unit's wear and the indoor units' own, and the warm-up's electricity
    # (a start in the later steps counts as the share it adds)
    assert abs(lag) < 0.05


def test_indoor_units_take_turns_within_the_outdoor_run():
    """The office, just started and warm enough, stops after its own five minutes; the outdoor
    unit runs its fifteen all the same, another room taking over."""
    pr = problem(lambda h: 0.3, Ta=(22.5, 17.0, 21.5, 21.0, 19.0))
    pr.units[0].on, pr.units[0].since_min = True, 3.0
    plan = mpc.solve(pr)
    starts = (plan.t[:-1] - plan.t[0]) / MIN
    mids = starts + np.diff(plan.t) / MIN / 2
    assert plan.share["office"][0] > 0.99  # its own minimum run: the step under way
    assert not plan.on["office"][(starts >= 3) & (starts < 15)].any()  # then off: it is warm
    ac = np.max([plan.share[u] for u in ("office", "bedroom", "living")], axis=0)
    assert (ac[mids < 12] > 0.99).all()  # the outdoor unit keeps its fifteen minutes


def test_the_outdoor_pause_holds_every_indoor_unit():
    """The office stopped two minutes ago: the bedroom, cold and off for long, waits out the
    outdoor unit's pause too (each unit's own would have let it start at once)."""
    pr = problem(lambda h: 0.3, Ta=(21.0, 16.5, 21.5, 21.0, 19.0))
    pr.units[0].on, pr.units[0].since_min = False, 2.0
    plan = mpc.solve(pr)
    starts = (plan.t[:-1] - plan.t[0]) / MIN
    mids = starts + np.diff(plan.t) / MIN / 2
    for u in ("office", "bedroom", "living"):
        assert not plan.on[u][mids < 8].any()
    assert plan.on["bedroom"][(starts >= 8) & (starts < 30)].any()
    alone = mpc.solve(dataclasses.replace(pr, settings=mpc.Settings(min_off_min=0.0)))
    assert alone.on["bedroom"][mids < 8].any()  # with no pause of the outdoor unit's, sooner


def test_outdoor_state():
    pr = problem(lambda h: 0.3)
    assert mpc.outdoor_state(pr, "heat") == (False, 1e9)
    pr.units[0].since_min, pr.units[1].since_min = 4.0, 30.0
    assert mpc.outdoor_state(pr, "heat") == (False, 4.0)  # off since the last one stopped
    pr.units[1].on = True
    assert mpc.outdoor_state(pr, "heat") == (True, 30.0)
    pr.outdoor_since_min = 42.0  # another ran before it took over
    assert mpc.outdoor_state(pr, "heat") == (True, 42.0)
    pr.units[1].run_mode = "cool"
    assert mpc.outdoor_state(pr, "heat") == (None, 1e9)  # in the other mode: it may stop to switch


def test_start_energy_counts_and_bundles():
    """A start of the outdoor unit costs energy of its own: dear starts mean fewer of them."""
    cheap = problem(lambda h: 0.3)
    p = cheap.sys.params
    p.plant["Estart"] = 0.0
    a = mpc.solve(cheap)
    dear = problem(lambda h: 0.3)
    dear.sys.params.plant["Estart"] = 0.5  # half a kWh per start: absurd, to see it
    b = mpc.solve(dear)

    def starts(plan):
        on = np.max([plan.share[u] for u in ("office", "bedroom", "living")], axis=0) > 0.5
        return int(np.sum(on[1:] & ~on[:-1]) + on[0])

    assert starts(b) <= starts(a)
    assert b.cost["energy"] > a.cost["energy"] or starts(b) < starts(a)


def test_no_heating_up_just_to_air_it_out():
    """What an airing lets out goes with the room's temperature: heating a room up just
    before it is aired is no way to soften the dip."""
    free = problem(lambda h: 0.3, Ta=(21.0, 19.0, 21.5, 22.0, 20.0))
    a0 = free.t[0] + 60 * MIN
    a0 = int(a0 // (30 * MIN) * 30 * MIN + 30 * MIN)
    aired = problem(lambda h: 0.3, Ta=(21.0, 19.0, 21.5, 22.0, 20.0))
    aired.airing = airing_for(aired, [a0])
    p0, p1 = mpc.solve(free), mpc.solve(aired)
    assert p1.airing == [(a0, a0 + 10 * MIN)]
    before = (p0.t[1:] <= a0)
    dts = np.diff(p0.t) / 3.6e6
    heat = lambda p: sum(float(np.sum(np.abs(p.heat[u.id])[before] * dts[before]))
                         for u in aired.units if u.zone in aired.sys.layout.window_zones)
    assert heat(p1) <= heat(p0) + 0.15  # kWh: no stocking up before the windows open


def _start_slips(steps=14):
    """Replan every five minutes, do what each first step says: how often is a start that a
    plan put just ahead put off again by the next?"""
    st = mpc.Settings(horizon_max_h=12)
    t0 = ms(2026, 1, 14, 22, 30)
    x = problem(lambda h: 0.43, Ta=(20.4, 19.0, 20.0, 21.5, 19.8), settings=st, t0=t0).x0.copy()
    S = default_layout()
    on, since, last, slips = {}, {}, None, 0
    for i in range(steps):
        t = t0 + i * 5 * MIN
        p = problem(lambda h: 0.43, settings=st, t0=t)
        p.x0 = x.copy()
        for u in p.units:
            u.on, u.since_min = on.get(u.id, False), since.get(u.id, 1e9)
        plan = mpc.solve(p)
        sh = plan.share["living"]
        start = next((plan.t[j] for j in range(len(sh)) if sh[j] > 0.3), None)
        if sh[0] < 0.5 and start is not None and last is not None and start > last + MIN:
            slips += 1
        last = start if sh[0] < 0.5 else None
        Ad, Bd = p.sys.discretize(5 / 60)
        heat = np.zeros(len(S.units))
        for j, u in enumerate(S.units):
            now_on = plan.share[u.id][0] > 0.5
            since[u.id] = 5.0 if now_on != on.get(u.id, False) else since.get(u.id, 1e9) + 5
            on[u.id] = now_on
            heat[j] = plan.heat[u.id][0] if now_on else 0.0
        x = Ad @ x + Bd @ np.concatenate([heat, p.dist[0], np.zeros(p.sys.nw)])
    return slips


def test_a_promised_start_is_not_put_off_plan_after_plan():
    """Later steps are shares, and a start there counted by its share looks cheaper than one
    now: without weighing a start now, each plan put it off by a step (3 times here)."""
    assert _start_slips() <= 1


def test_fan_level_limit_caps_the_heat():
    L = default_layout()
    pr = problem(lambda h: 0.3, Ta=(18.0, 17.0, 17.0, 19.0, 18.0))
    cap = np.full(pr.N, np.nan)
    cap[: pr.N // 2] = 0  # the quietest level only, the first half of the plan
    pr.units = [mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1), max_level=cap if u.id == "living" else None)
                for u in L.units]
    plan = mpc.solve(pr)
    from climate_optimizer.model.thermal import level_heat
    lowest = np.abs(level_heat(pr.sys.params, "living", 0, 1, pr.dist[:, DIST.index("tout")]))
    first = np.arange(pr.N) < pr.N // 2
    assert np.all(np.abs(plan.heat["living"][first]) <= lowest[first] + 1e-6)
    assert np.abs(plan.heat["living"]).max() > lowest.max() + 0.1  # cold: more once allowed


def _summer(vent, hassle=0.1):
    import math as _m
    st = mpc.Settings(season="cool")
    pr = problem(lambda h: 0.3, tout=20.0, Ta=(26.5, 26.0, 26.5, 26.0, 26.0), settings=st, t0=ms(2026, 7, 14, 18, 2),
                 comfort={"office": 24.0, "bedroom": 23.0, "living": 24.0, "bath": 24.0})
    mids = (pr.t[:-1] + pr.t[1:]) / 2
    hours = np.array([(datetime.fromtimestamp(m / 1000, TZ).hour + datetime.fromtimestamp(m / 1000, TZ).minute / 60) for m in mids])
    pr.dist[:, DIST.index("tout")] = 23 + 7 * np.cos((hours - 16) / 24 * 2 * _m.pi)  # 16 °C at 4:00, 30 °C at 16:00
    if vent:
        pr.venting = mpc.Venting(allowed=np.ones(pr.N, bool), open_now=np.zeros(pr.N), hassle=hassle,
                                 tref={z: pr.comfort[z] for z in pr.sys.layout.window_zones})
    return pr


def test_venting_cools_with_the_night_air():
    shut, vented = mpc.solve(_summer(False)), mpc.solve(_summer(True))
    on = vented.vent > 0.25  # later steps are shares: open part of the time, or tilted
    opens = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    pr = _summer(True)
    tout = pr.dist[:, DIST.index("tout")]
    assert 1 <= opens <= 2  # not open and shut all the time
    assert np.all(tout[on] < pr.comfort["living"][on])  # only while the outside air is the cooler
    kwh = lambda p: float(np.sum(p.electric * np.diff(p.t) / 3.6e6))
    assert kwh(vented) < kwh(shut) - 0.2 and vented.cost["total"] < shut.cost["total"]
    for u in ("office", "bedroom", "living"):  # no unit cools against open windows
        assert np.all(vented.share[u] <= 1.0 - vented.vent + 1e-6)


def test_no_venting_when_it_only_lets_the_heat_out():
    pr = problem(lambda h: 0.3)
    pr.venting = mpc.Venting(allowed=np.ones(pr.N, bool), open_now=np.zeros(pr.N), hassle=0.1,
                             tref={z: pr.comfort[z] for z in pr.sys.layout.window_zones})
    plan = mpc.solve(pr)
    assert plan.vent.max() < 0.01


def test_the_step_under_way_is_held():
    """On the clock, a plan leaves the step under way as it runs: decided once, by the plan before."""
    L = default_layout()
    warm = problem(lambda h: 0.6, Ta=(23.0, 21.0, 23.5, 23.0, 22.0))
    warm.units = [mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1), on=u.id == "living", since_min=30.0, hold=True)
                  for u in L.units]
    p = mpc.solve(warm)
    assert p.share["living"][0] > 0.99  # warm and dear, but it runs: until the step ends
    cold = problem(lambda h: 0.2, Ta=(17.0, 16.0, 17.0, 18.0, 17.0))
    cold.units = [mpc.UnitSpec(u.id, u.kind, u.zone, levels=(0, u.levels - 1), on=False, since_min=60.0, hold=True)
                  for u in L.units]
    p = mpc.solve(cold)
    assert p.share["living"][0] < 0.01 and p.share["living"][1] > 0.99  # cold: on from the next step


def test_heat_left_at_the_end_follows_the_rooms_function_then():
    """A room in frost protection at the end of the plan is not to be stocked up to its comfort
    temperature (an office over the weekend)."""
    fns = {f.id: f for f in default_functions()}
    std = {"office": fns["standard"], "bedroom": fns["standard"], "living": fns["standard"], "bath": fns["standard"]}
    frost = {**std, "office": fns["frost"]}
    a = mpc.solve(problem(lambda h: 0.41, tout=3.0, Ta=(16.5, 19.0, 20.5, 21.5, 19.5), functions=std))
    b = mpc.solve(problem(lambda h: 0.41, tout=3.0, Ta=(16.5, 19.0, 20.5, 21.5, 19.5), functions=frost))
    dt = np.diff(b.t) / 3.6e6
    office = lambda p: float(np.sum(np.abs(p.heat["office"]) * dt))
    assert office(b) < 0.5 * office(a)  # frost: no stocking up for the end
    assert b.temp["office"][-1] < a.temp["office"][-1] - 2


def test_a_fixed_tariff_with_a_night_rate():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from climate_optimizer.config import PriceConfig
    from climate_optimizer.inputs import fixed_price_at, fixed_prices

    tz = ZoneInfo("Europe/Berlin")
    cfg = PriceConfig.model_validate({"source": "fixed", "fixed_price": 0.32, "fixed_periods": [
        {"start": "22:00", "end": "06:00", "price": 0.24},
        {"start": "00:00", "end": "24:00", "price": 0.20, "days": ["Sa", "su"]},
    ]})
    at = lambda *a: fixed_price_at(cfg, datetime(*a, tzinfo=tz))
    assert at(2026, 11, 12, 12, 0) == 0.32 and at(2026, 11, 12, 22, 0) == 0.24 and at(2026, 11, 13, 5, 59) == 0.24
    assert at(2026, 11, 13, 6, 0) == 0.32  # Friday morning
    assert at(2026, 11, 14, 12, 0) == 0.20 and at(2026, 11, 15, 23, 0) == 0.20  # the weekend, listed later, wins
    assert at(2026, 11, 16, 3, 0) == 0.24  # Sunday night into Monday: the night rate
    now = datetime(2026, 11, 12, 10, 7, tzinfo=tz).timestamp() * 1000
    iv = fixed_prices(cfg, now, tz)
    assert iv[0][0] <= now - 864e5 and iv[-1][1] >= now + 3 * 864e5
    assert all(b == c for (_, b, _), (c, _, _) in zip(iv, iv[1:]))  # no gaps
    assert all(e - s <= 3_600_000 for s, e, _ in iv)
    night = [p for s, e, p in iv if datetime.fromtimestamp(s / 1000, tz).hour == 23 and datetime.fromtimestamp(s / 1000, tz).weekday() < 4]
    assert night and set(night) == {0.24}
    with pytest.raises(Exception):
        PriceConfig.model_validate({"fixed_periods": [{"start": "25:00", "end": "06:00", "price": 0.2}]})
    with pytest.raises(Exception):
        PriceConfig.model_validate({"fixed_periods": [{"start": "22:00", "end": "06:00", "price": 0.2, "days": ["xx"]}]})


def test_a_unit_asked_to_run_runs_while_the_windows_are_open_to_cool():
    pr = _summer(True)
    pr.venting.open_now = np.where((pr.t[:-1] - pr.t[0]) < 10 * MIN, 1.0, 0.0)  # every window open now
    f = np.zeros(pr.N)
    f[(pr.t[:-1] - pr.t[0]) < 15 * MIN] = 1.0
    pr.units = [dataclasses.replace(u, forced=f) if u.id == "bedroom" else u for u in pr.units]
    plan = mpc.solve(pr)  # no "no feasible plan"
    assert plan.share["bedroom"][0] > 0.99


def test_a_unit_running_in_the_other_mode_may_stop_at_once():
    pr = problem(lambda h: 0.3, Ta=(23.5, 23.0, 24.0, 23.0, 23.0), tout=18.0)
    pr.units = [dataclasses.replace(u, on=True, since_min=2.0, hold=True, run_mode="heat", modes=("heat", "cool"))
                if u.id == "living" else u for u in pr.units]
    cool, _ = mpc.solve_mode(pr, "cool")
    heat, _ = mpc.solve_mode(pr, "heat")
    assert heat.share["living"][0] > 0.99  # in its own mode, its minimum run holds
    assert cool is None or cool.share["living"][0] < 0.01 or cool.share["living"][0] > 0.99  # in the other: free, not forced
    pr2 = dataclasses.replace(pr, units=[dataclasses.replace(u, run_mode="cool") if u.id == "living" else u for u in pr.units])
    h2, _ = mpc.solve_mode(pr2, "heat")
    assert h2.share["living"][0] < 0.01  # running to cool, a heating plan need not keep it on (it is warm)


def test_a_tariff_time_from_midnight_to_midnight_is_the_whole_day():
    from zoneinfo import ZoneInfo as _Z

    from climate_optimizer.config import PriceConfig
    from climate_optimizer.inputs import fixed_price_at

    tz = _Z("Europe/Berlin")
    cfg = PriceConfig.model_validate({"fixed_price": 0.3, "fixed_periods": [{"start": "00:00", "end": "00:00", "price": 0.2, "days": ["sa"]}]})
    assert fixed_price_at(cfg, datetime(2026, 11, 14, 13, 0, tzinfo=tz)) == 0.2
    assert fixed_price_at(cfg, datetime(2026, 11, 15, 13, 0, tzinfo=tz)) == 0.3


def test_each_solve_is_logged():
    import dataclasses

    pr = problem(lambda h: 0.3, Ta=(19.0, 17.0, 19.0, 21.0, 19.0))
    log = []
    mpc.solve(pr, log)
    assert log and all(x[2] == "optimal" and x[1] >= 0 for x in log)
    assert {x[0] for x in log} & {"heat", "cool"}
    n = len(log)
    mpc.solve(pr)
    assert len(log) == n  # a solve without a log adds nothing to an earlier one
    # a solve stopped by the limit says so
    tight = dataclasses.replace(pr, settings=dataclasses.replace(pr.settings, time_limit_s=1e-4))
    log2 = []
    try:
        mpc.solve(tight, log2)
    except RuntimeError:
        pass
    assert any(x[2].startswith("time limit") for x in log2), log2


def test_a_start_is_weighed_at_the_end_of_the_on_off_steps():
    """Weighed against a start just after the on/off steps: a minimum run at their end, not
    one through all of them (with them two hours long, that was never the cheaper)."""
    t0 = ms(2026, 1, 14, 13, 2, 30)
    pr = problem(lambda h: 0.3, t0=t0)
    nf, ks = mpc.start_window(pr)
    assert ks == 0 and nf == 4  # a quarter of an hour: a start now, as ever
    pr = problem(lambda h: 0.3, t0=t0, settings=dataclasses.replace(mpc.Settings(), binary_h=2.0))
    nf, ks = mpc.start_window(pr)
    end = (pr.t[nf] - pr.t[0]) / MIN
    assert (end - (pr.t[ks] - pr.t[0]) / MIN) == 15.0  # the last 15 minutes (the minimum run)


def test_shift_start_moves_the_plan_on():
    t_prev = np.array([0, 2, 7, 12, 27], dtype=float) * MIN
    share = np.array([1.0, 1.0, 0.0, 0.6])
    t = np.array([5, 7, 12, 27, 57], dtype=float) * MIN
    assert list(mpc.shift_start(t_prev, share, t)) == [1.0, 0.0, 0.6, 0.0]  # past the plan's end: nothing


def _hard(**kw):
    st = dataclasses.replace(mpc.Settings(), binary_h=1.0, time_limit_s=30, **kw)
    return problem(lambda h: 0.3 + 0.2 * ((h % 24) > 17), Ta=(19.0, 17.0, 19.0, 21.0, 19.0), settings=st)


def test_a_solve_starts_from_a_plan_and_stops_once_it_stops_improving():
    pr = _hard(stall_s=0)
    log = []
    cold = mpc.solve(pr, log)
    assert log[0][3] == "cold" and log[0][2] in ("optimal", "time limit")
    # from that plan itself: as good, and said so
    log = []
    warm, obj = mpc.solve_mode(pr, cold.mode, start=cold.share)
    assert warm is not None
    log2 = []
    mpc.solve(pr, log2, prev=cold)
    assert log2[0][3] == "warm"
    # a start that cannot be (on and off by turns, under the minimum run): dropped, a plan all the same
    bad = {u: np.tile([1.0, 0.0], pr.N)[:pr.N] for u in cold.share}
    p, o = mpc.solve_mode(pr, cold.mode, start=bad)
    assert p is not None and np.isfinite(o)


def test_a_solve_stops_once_its_plan_stops_improving():
    """A plan the solver cannot prove the best within the gap before its time limit: stopped
    once it has not improved for a while, with the plan it has, and said so."""
    price = lambda h: 0.30 + 0.12 * (16 <= h % 24 < 20) - 0.08 * (h % 24 < 6) + 0.02 * np.sin(h * 2.1)
    st = dataclasses.replace(mpc.Settings(), binary_h=1.0, time_limit_s=25, stall_s=1.0)
    pr = problem(price, Ta=(20.8, 18.8, 21.4, 21.8, 19.8), settings=st, t0=ms(2026, 1, 14, 13, 0))
    log = []
    plan = mpc.solve(pr, log)
    assert plan is not None and any(x[2] == "stopped early" for x in log), log
    assert all(x[1] < 25 for x in log)


def test_without_highspy_scipy_solves(monkeypatch):
    monkeypatch.setattr(mpc, "_highspy", None)
    log = []
    plan = mpc.solve(problem(lambda h: 0.3), log)
    assert plan is not None and log[0][3] == "cold (no highspy)" and log[0][2] == "optimal"


def test_a_start_that_must_not_count_does_not_end_a_solve():
    """A plan asked for after a change starts from the plan before, but that alone may not stop
    it early: from the best plan there is, it runs on to prove it (or to its limit)."""
    price = lambda h: 0.30 + 0.12 * (16 <= h % 24 < 20) - 0.08 * (h % 24 < 6) + 0.02 * np.sin(h * 2.1)
    st = dataclasses.replace(mpc.Settings(), binary_h=0.5, time_limit_s=30, stall_s=0)
    pr = problem(price, Ta=(20.8, 18.8, 21.4, 21.8, 19.8), settings=st, t0=ms(2026, 1, 14, 13, 0))
    best, _ = mpc.solve_mode(pr, "heat")
    quick = dataclasses.replace(pr, settings=dataclasses.replace(st, stall_s=0.2))
    log = []
    mpc._solves.log = log
    try:
        mpc.solve_mode(quick, "heat", start=best.share, start_counts=False)
    finally:
        mpc._solves.log = None
    assert log[0][3] == "warm" and log[0][2] != "stopped early", log


def test_a_start_check_holds_the_other_units():
    """Weighed with the other units as the plan has them: a solve of next to nothing."""
    log = []
    price = lambda h: 0.30 + 0.12 * (16 <= h % 24 < 20) - 0.08 * (h % 24 < 6) + 0.02 * np.sin(h * 2.1)
    # the on/off steps a quarter of an hour: the units start just after them, a start each to weigh
    # (with an hour of them, the plan starts them within it, the indoor units taking turns)
    st = dataclasses.replace(mpc.Settings(), binary_h=0.25, time_limit_s=30)
    pr = problem(price, Ta=(20.8, 18.8, 21.4, 21.8, 19.8), settings=st, t0=ms(2026, 1, 14, 13, 0))
    mpc.solve(pr, log)
    checks = [x for x in log if x[0].startswith("start ")]
    assert checks and all(x[0].endswith("(others held)") for x in checks), log
