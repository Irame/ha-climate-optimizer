"""What the units drew, as measured: only while one runs, at most the electric limit."""

from types import SimpleNamespace

import numpy as np

from climate_optimizer.energy import electric_cap, units_kw


class FakeGrid:
    def __init__(self, phase, running, step_min=5):
        self.phase = np.asarray(phase, float)
        self.run = np.asarray(running, float)
        self.step_min = step_min
        self.t = np.arange(len(self.phase)) * step_min * 60_000.0

    @property
    def K(self):
        return len(self.t)

    @property
    def dt_h(self):
        return self.step_min / 60

    def unit_running(self, uid):
        return self.run


LAYOUT = SimpleNamespace(ac_units=[SimpleNamespace(id="living")])


def test_only_while_a_unit_runs_and_shortly_after():
    run = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    g = FakeGrid([2.5] * 10, run)
    prof = np.full(24, 0.2)
    hod = np.zeros(10, int)
    kw = units_kw(g, LAYOUT, prof, hod, None)
    # before it starts: the oven, not the units; running and ten minutes after (two steps): the units'
    assert list(kw[:2]) == [0, 0]
    assert np.allclose(kw[2:7], 2.3)
    assert list(kw[7:]) == [0, 0, 0]


def test_never_more_than_the_electric_limit():
    g = FakeGrid([4.0, 1.0, np.nan], [1, 1, 1])
    kw = units_kw(g, LAYOUT, np.full(24, 0.1), np.zeros(3, int), 2.2)
    assert kw[0] == 2.2 and np.isclose(kw[1], 0.9) and np.isnan(kw[2])
    # what the phase draws below its usual other loads is nothing, not less
    assert units_kw(FakeGrid([0.05], [1]), LAYOUT, np.full(24, 0.1), np.zeros(1, int), None)[0] == 0


def test_the_limit_caps_once_training_saw_it_reached():
    params = SimpleNamespace(plant={"Pmax": 2.24})

    def planner(hours):
        return SimpleNamespace(model=lambda: (None, params), report={"plant": {"hours_at_limit": hours}})

    assert electric_cap(planner(24.3)) == 2.24
    assert electric_cap(planner(0.2)) is None  # not reached: the limit is only at least that
    assert electric_cap(SimpleNamespace(model=lambda: (None, params), report=None)) is None


def test_bars_of_a_month_a_year_and_all_years():
    from datetime import date

    from climate_optimizer.energy import bars

    day = {"exp": 10.0, "exp_eur": 3.0, "meas": 9.0, "meas_eur": 2.7, "exp_c": 10.0, "meas_c": 9.0, "hc": 24, "h": 24, "n": 24, "v": 2}
    kept = {"2026-11-30": day, "2026-12-01": day, "2026-12-02": {**day, "exp": None, "exp_c": None, "hc": 0}}
    today = date(2026, 12, 3)
    now = {**day, "meas": 4.0, "h": 10}
    m = bars(kept, now, today, "month", None)
    assert m["at"] == "2026-12" and len(m["bars"]) == 31 and m["prev"] == "2026-11" and m["next"] is None
    b1, b2, b3, b4 = m["bars"][:4]
    assert b1["meas"] == 9.0 and b1["days"] == 1
    assert "exp" not in b2 and b2["meas"] == 9.0  # no plan that day: measured only
    assert b3["so_far"] and b3["meas"] == 4.0
    assert "days" not in b4
    assert m["total"]["meas"] == 22.0 and m["total"]["exp"] == 20.0 and m["total"]["days"] == 3
    nov = bars(kept, now, today, "month", "2026-11")
    assert nov["prev"] is None and nov["next"] == "2026-12" and len(nov["bars"]) == 30
    assert bars(kept, now, today, "month", "2025-01")["at"] == "2026-11"  # before the first day kept: the first month
    y = bars(kept, now, today, "year", "2026")
    assert len(y["bars"]) == 12 and y["bars"][10]["meas"] == 9.0 and y["bars"][11]["meas"] == 22.0 and y["bars"][11]["days"] == 3
    assert y["prev"] is None and y["next"] is None
    a = bars(kept, None, today, "all", None)
    assert [b["key"] for b in a["bars"]] == ["2026"] and a["bars"][0]["meas"] == 27.0
