"""Planning the next hours: when each unit runs and how hard.

The plan minimises, over a horizon reaching to the end of the known prices,

    electricity × price  +  comfort cost of every zone  +  starts × start cost
    +  the value of heat missing from the rooms at the end

subject to the learned thermal model, each unit's lowest and highest fan
level, the shared outdoor unit's capacity, its minimum run and off times and
each unit's own (the indoor units may take turns within a run of the outdoor
unit), and the times a unit must not run. On/off are binary, the heat between the
lowest and highest level is continuous (the dispatcher turns it into fan
levels minute by minute), and the comfort costs are convex pieces. That
makes a mixed-integer linear programme, solved with HiGHS.

Steps are 5 minutes for the first two hours, 15 minutes to hour six and 30
minutes after that: what happens now has to be right; what happens
tomorrow only has to be about right, it gets planned again. Only the
first quarter hour decides on or off as such (the minimum run time makes
that the decision that counts); after that "on" is the share of a step a
unit runs, which keeps the programme small and fast.

Heating and cooling: all AC units share one outdoor unit, so they run in the
same mode. When the rooms would drift both too cold and too warm, both
modes are planned and the cheaper plan wins.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
import os
import sys
import threading
import time
import types
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

try:  # HiGHS itself: a solve can start from a plan and stop once it stops improving
    import highspy as _highspy
except Exception:  # pragma: no cover - without it scipy's milp, from cold, to the time limit
    _highspy = None

from .comfort import ComfortFunction, Side
from .model.layout import Layout, Params
from .model.thermal import DIST, System, build, capacity_factor, carnot_cool, carnot_heat, level_heat, outdoor_unit, plant_base

MIN = 60_000
EXTRA_EDGES = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0)  # kW of total heat: the high-load extra in pieces


@dataclass
class Settings:
    horizon_min_h: float = 30.0  # past the known prices: the same hour of the day before. Long enough that the end of the plan (where it lets rooms cool, its heat being of no use any more) is past the day it plans
    horizon_max_h: float = 36.0
    fine_h: float = 2.0  # 5-minute steps up to here
    binary_h: float = 0.25  # on/off decided as such up to here, as a share of each step after
    mid_h: float = 6.0  # 15-minute steps up to here, 30 after
    start_cost: float = 0.03  # € per start of the outdoor unit (the compressor's wear; its electricity is the model's)
    min_run_min: float = 15.0  # the outdoor unit: it runs while any AC unit does, the indoor units taking turns
    min_off_min: float = 10.0  # and once stopped, no AC unit runs this long
    indoor_min_run_min: float = 5.0  # each AC indoor unit on its own
    indoor_min_off_min: float = 5.0
    indoor_start_cost: float = 0.01  # € per start of an indoor unit: no switching a room for a fraction of a cent
    heater_min_run_min: float = 1.0  # heaters: no compressor to spare, no cost to a start
    heater_min_off_min: float = 1.0
    heater_off_after_run_min: float = 2.0  # a heater's run stopped or over: off this long, at once
    terminal_quantile: float = 0.25  # missing heat at the end is valued at this price quantile
    window_assume_open_min: float = 10.0  # an open window is assumed closed after this
    window_open_after_min: float = 2.0  # an opened window counts once open this long (a step onto the balcony does not)
    plan_correction: bool = True  # plans corrected by how far the plans of an hour ago missed
    plan_lead_s: float = 0.0  # plan this long before each five-minute mark; 0: by itself, from how long plans take
    season: str = "auto"  # auto | heat | cool
    heat_below_outdoor: float = 20.0  # auto: heating only if it gets colder than this within a day
    cool_above_outdoor: float = 20.0  # auto: cooling only if it gets warmer than this within a day
    time_limit_s: float = 20.0
    mip_gap: float = 0.01
    warm_start: bool = True  # each solve starts from the last plan (its on/off moved on to now)
    stall_s: float = 10.0  # a solve stops once its plan has not improved for this long; 0: only the time limit
    # overrides (overrides.py)
    override_reached_k: float = 0.2  # a room's target counts as reached within this
    override_give_up_h: float = 12.0  # one not reached in this long is dropped
    override_margin_min: float = 15.0  # the plan holds a target this much past when it should be reached
    # correcting the plans by the model's misses (planner.update_correction)
    correction_limit_kw: float = 0.5  # no more extra heat than this either way, per room
    correction_take_up_h: float = 1.7  # a miss taken up within about this long (a gain of 0.05 a five minutes)
    correction_half_life_h: float = 24.0  # and fading by half in this long once the misses stop
    # fan levels
    level_hold_min: float = 2.0  # a level set is kept at least this long (dispatch.py)
    explore_block_h: float = 3.0  # trying every level: each level's turn lasts this long
    # training (trainer.py, model/fit.py)
    models_kept: int = 10  # trained models kept to go back to
    power_min_days: float = 3.0  # days under a new power control before training on them alone
    check_share: float = 0.25  # of the whole days, the latest this share are held back to check the model on
    training_effort: int = 60  # model runs at most in the main fit (more: slower, perhaps a little better)
    exclude_after_h: float = 6.0  # a time not to train on is left out this long after too
    # finding the outdoor unit's defrosts in its phase (model/defrost.py)
    defrost_drop: float = 0.45  # the phase below this share of what it drew before
    defrost_max_min: float = 20.0  # and back within this long
    defrost_min_kw: float = 0.8  # having drawn at least this before
    defrost_dip_kw: float = 0.6  # with another load on the phase: falling by this much, back within defrost_max_min...
    defrost_warm_k: float = 0.3  # ...and the outdoor unit's thermometer warming by this meanwhile

    @staticmethod
    def from_dict(d: dict) -> Settings:
        # a field left empty keeps its default (None would break planning)
        return Settings(**{k: v for k, v in d.items() if k in Settings.__dataclass_fields__ and v is not None})


@dataclass
class UnitSpec:
    """What a unit may do over the horizon."""

    id: str
    kind: str  # ac | heater
    zone: str
    levels: tuple[int, int] = (0, 3)  # lowest and highest fan level allowed
    allowed: np.ndarray | None = None  # (N,) bool; False = must be off
    on: bool = False  # running now
    since_min: float = 1e9  # minutes in the current on/off state
    modes: tuple[str, ...] = ("heat", "cool")
    forced: np.ndarray | None = None  # (N,) share of each step it must run (a run override), whatever else holds
    max_level: np.ndarray | None = None  # (N,) highest fan level a rule allows per step, nan where any
    hold: bool = False  # the first step stays as it runs now: the step was decided by the plan before
    run_mode: str | None = None  # heat | cool: what it runs in now (its minimum run and hold hold only in that mode)


@dataclass
class Airing:
    """Airing the whole apartment: a candidate opens the window zones aired (those in tref) for its
    interval; a window room left out (the bath) is not opened with them, its units not held off."""

    cand: list[tuple[int, int]]  # (start ms, end ms)
    groups: list[tuple[list[int], int]]  # the candidates of a day, and how many of them to take
    # The first day is decided as such; later ones as shares, the best taken: they only
    # preview, are planned again on their day, and keep the problem quick.
    min_gap_ms: float  # from one airing's start to the next
    tref: dict[str, np.ndarray]  # window zone aired -> (N,) the air temperature its loss is reckoned from


@dataclass
class Venting:
    """Windows open for as long as it pays, to cool with the outside air (a summer night):
    every window zone aired (those in tref) at once, a share of each step, each opening priced for the bother."""

    allowed: np.ndarray  # (N,) bool: may be open then
    open_now: np.ndarray  # (N,) share already open (windows open now, for their first minutes)
    hassle: float  # € for opening them
    tref: dict[str, np.ndarray]  # window zone aired -> (N,) the air temperature the exchange is reckoned from


@dataclass
class Problem:
    sys: System
    t: np.ndarray  # (N+1,) step boundaries, ms
    dist: np.ndarray  # (N, len(DIST))
    window: np.ndarray  # (N, nw) open fraction of each step
    price: np.ndarray  # (N,) €/kWh
    x0: np.ndarray  # (n,) state now
    comfort: dict[str, np.ndarray]  # zone -> (N,) comfort temperature
    functions: dict[str, list[ComfortFunction]]  # zone -> (N,) function per step
    units: list[UnitSpec]
    settings: Settings = field(default_factory=Settings)
    airing: Airing | None = None
    venting: Venting | None = None
    outdoor_since_min: float | None = None  # some AC unit running: since they were last all off (their proxies' history)

    @property
    def N(self) -> int:
        return len(self.t) - 1

    @property
    def dt_h(self) -> np.ndarray:
        return np.diff(self.t) / 3.6e6


@dataclass
class Plan:
    mode: str  # heat | cool: the AC units' mode
    t: np.ndarray  # (N+1,)
    on: dict[str, np.ndarray]  # unit -> (N,) bool: runs in (some of) the step
    share: dict[str, np.ndarray]  # unit -> (N,) share of the step running (0/1 in 5-minute steps)
    heat: dict[str, np.ndarray]  # unit -> (N,) kW into the zone (negative when cooling)
    temp: dict[str, np.ndarray]  # zone -> (N+1,) predicted air temperature
    comfort: dict[str, np.ndarray]  # zone -> (N,)
    electric: np.ndarray  # (N,) kW of all units
    price: np.ndarray  # (N,)
    cost: dict[str, float]  # energy, comfort, starts, terminal, total (€)
    status: str
    seconds: float
    gap: float | None = None
    alternatives: dict[str, float] = field(default_factory=dict)  # mode -> objective of the others tried
    comfort_cost: dict[str, float] = field(default_factory=dict)  # zone -> € of deviation over the plan
    airing: list[tuple[int, int]] = field(default_factory=list)  # (start ms, end ms) of the airings chosen
    airing_cost: float | None = None  # what they add to the plan's cost (€), heating them back up included
    airing_share: np.ndarray | None = None  # per candidate, as solved (shares when relaxed)
    vent: np.ndarray | None = None  # (N,) share of each step the windows are open to cool
    cop: np.ndarray | None = None  # (N,) the AC units' heat (cold) over what the outdoor unit draws for it; NaN where off

    def step_at(self, t_ms: float) -> int | None:
        if self.t[0] - 5 * MIN <= t_ms < self.t[0]:
            return 0  # a clock a little behind the planner's
        k = int(np.searchsorted(self.t, t_ms, side="right")) - 1
        return k if 0 <= k < len(self.t) - 1 else None

    def to_dict(self) -> dict:
        r = lambda a, d=3: [None if not np.isfinite(v) else round(float(v), d) for v in a]
        return {
            "mode": self.mode, "t": [int(v) for v in self.t],
            "on": {u: [bool(v) for v in a] for u, a in self.on.items()},
            "share": {u: r(a, 2) for u, a in self.share.items()},
            "heat": {u: r(a) for u, a in self.heat.items()},
            "temp": {z: r(a, 2) for z, a in self.temp.items()},
            "comfort": {z: r(a, 2) for z, a in self.comfort.items()},
            "electric": r(self.electric), "price": r(self.price, 4),
            "cost": {k: round(v, 4) for k, v in self.cost.items()},
            "status": self.status, "seconds": round(self.seconds, 2), "gap": self.gap,
            "alternatives": {k: round(v, 4) for k, v in self.alternatives.items()},
            "comfort_cost": {k: round(v, 4) for k, v in self.comfort_cost.items()},
            "airing": [[int(a), int(b)] for a, b in self.airing],
            "vent": None if self.vent is None else r(self.vent, 2),
            "airing_cost": None if self.airing_cost is None else round(self.airing_cost, 4),
            "cop": None if self.cop is None else r(self.cop, 2),
        }


# ---- the step grid --------------------------------------------------------------------
def step_grid(t0_ms: int, price_end_ms: int | None, s: Settings) -> np.ndarray:
    """Boundaries from now to the horizon. The first step ends at the next
    5-minute mark (at least a minute away); later ones sit on their own grid."""
    h = 3.6e6
    end = t0_ms + s.horizon_max_h * h
    if price_end_ms is not None:
        end = min(end, max(price_end_ms, t0_ms + s.horizon_min_h * h))
    else:
        end = t0_ms + s.horizon_min_h * h
    t = [t0_ms, math.ceil((t0_ms + MIN) / (5 * MIN)) * 5 * MIN]
    for span, step in ((s.fine_h, 5), (s.mid_h, 15), (None, 30)):
        grid = step * MIN
        # the last span runs to the first mark at or after the end
        lim = math.ceil(end / grid) * grid if span is None else min(end, t0_ms + span * h)
        while t[-1] < lim:
            nxt = math.ceil((t[-1] + 1) / grid) * grid
            if nxt > lim:
                break
            t.append(nxt)
        if t[-1] >= end:
            break
    return np.array(t, dtype=np.int64)


def step_means(t: np.ndarray, times: np.ndarray, values: np.ndarray, kind: str = "linear") -> np.ndarray:
    """Average of a forecast over each step, sampled every 5 minutes.
    kind 'linear' interpolates points, 'hold' holds each value until the next."""
    out = np.empty(len(t) - 1)
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    for k in range(len(t) - 1):
        n = max(1, int(round((t[k + 1] - t[k]) / (5 * MIN))))
        s = t[k] + (np.arange(n) + 0.5) * (t[k + 1] - t[k]) / n
        if kind == "hold":
            idx = np.clip(np.searchsorted(times, s, side="right") - 1, 0, len(times) - 1)
            out[k] = np.mean(values[idx])
        else:
            out[k] = np.mean(np.interp(s, times, values))
    return out


def price_steps(t: np.ndarray, intervals: list[tuple[int, int, float]]) -> np.ndarray:
    """Time-weighted price of each step. Beyond the known prices a step takes
    the price from the same time a day earlier, else the last known one."""
    iv = sorted(intervals)
    if not iv:
        raise ValueError("no prices")
    starts = np.array([a for a, _, _ in iv], dtype=float)
    ends = np.array([b for _, b, _ in iv], dtype=float)
    vals = np.array([p for _, _, p in iv], dtype=float)
    last_end = ends.max()

    def at(ts):
        ts = np.asarray(ts, dtype=float)
        day = 864e5
        shifted = ts.copy()
        while True:
            late = shifted >= last_end
            if not late.any() or (shifted[late] - day < starts[0]).all():
                break
            shifted = np.where(late & (shifted - day >= starts[0]), shifted - day, shifted)
        i = np.clip(np.searchsorted(starts, shifted, side="right") - 1, 0, len(iv) - 1)
        inside = (shifted >= starts[i]) & (shifted < ends[i])
        return np.where(inside, vals[i], vals[np.argmax(ends)])

    out = np.empty(len(t) - 1)
    for k in range(len(t) - 1):
        n = max(1, int(round((t[k + 1] - t[k]) / MIN)))
        s = t[k] + (np.arange(n) + 0.5) * (t[k + 1] - t[k]) / n
        out[k] = at(s).mean()
    return out


# ---- solving -------------------------------------------------------------------------
class _Vars:
    def __init__(self):
        self.n = 0
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.c: list[float] = []
        self.integ: list[int] = []

    def add(self, count, lb=0.0, ub=np.inf, c=0.0, integer=False) -> np.ndarray:
        idx = np.arange(self.n, self.n + count)
        self.n += count
        self.lb += list(np.broadcast_to(lb, (count,)).astype(float))
        self.ub += list(np.broadcast_to(ub, (count,)).astype(float))
        self.c += list(np.broadcast_to(c, (count,)).astype(float))
        self.integ += [1 if integer else 0] * count
        return idx


class _Rows:
    def __init__(self):
        self.r: list[int] = []
        self.c: list[int] = []
        self.v: list[float] = []
        self.lo: list[float] = []
        self.hi: list[float] = []

    def add(self, cols, vals, lo=-np.inf, hi=np.inf):
        row = len(self.lo)
        self.r += [row] * len(cols)
        self.c += [int(c) for c in cols]
        self.v += [float(v) for v in vals]
        self.lo.append(lo)
        self.hi.append(hi)


def _discretize_cached(sys: System, dts: np.ndarray):
    cache = {}
    out = []
    for dt in dts:
        key = int(round(dt * 3600))
        if key not in cache:
            cache[key] = sys.discretize(key / 3600)
        out.append(cache[key])
    return out


def unit_bounds(params: Params, u: UnitSpec, mode: str, tout: np.ndarray, dts: np.ndarray, s: Settings):
    """Lowest and highest heat (kW, a magnitude) per step while running, and
    electricity per kW of heat."""
    N = len(tout)
    if u.kind == "heater":
        kw = params.units[u.id]["kw"]
        return np.full(N, kw), np.full(N, kw), np.ones(N)
    lo_l, hi_l = u.levels
    if u.max_level is not None:  # quiet times: no level above the rule's
        cap = np.asarray(u.max_level, float)
        hi_l = np.where(np.isfinite(cap), np.minimum(hi_l, np.nan_to_num(cap, nan=hi_l)), hi_l).astype(int)
        lo_l = np.minimum(lo_l, hi_l)
    m = 1 if mode == "heat" else 2
    lo = np.abs(level_heat(params, u.id, lo_l, m, tout))
    hi = np.abs(level_heat(params, u.id, hi_l, m, tout))
    return lo, hi, None


def cop(params: Params, mode: str, tin: np.ndarray, tout: np.ndarray) -> np.ndarray:
    eta = params.plant["eta"]
    return eta * (carnot_heat(tin, tout) if mode == "heat" else carnot_cool(tin, tout))


def reference_heat(params: Params) -> float:
    """A usual heat for the outdoor unit (kW), where its efficiency is drawn for comparison: the median
    of what the AC units make at their levels (at 7 °C), to the half kW. The model's alone, so the
    same on every page and for every plan."""
    q = [float(v) for u in params.units.values() for v in (u.get("heat") or []) if v and v > 0]
    return max(0.5, round(float(np.median(q)) * 2) / 2) if q else 2.0


def reference_cop(params: Params, mode: str, tout, qref: float, tin: float = 21.0) -> np.ndarray:
    """The outdoor unit's COP making qref kW (of cold when cooling) at outside temperatures tout, as the
    model has it: its base while running and its loss at high load included."""
    tout = np.asarray(tout, float)
    q = np.full(tout.shape + (1,), qref if mode == "heat" else -qref)
    qd, P = outdoor_unit(params, q, np.full(q.shape, tin), tout, np.ones(tout.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(tout) & (P > 1e-9), np.abs(qd[..., 0]) / P, np.nan)


def steady_store(params: Params, z: str, Ta: float, tout: float) -> float:
    """Heat (kWh above 0 °C) a zone holds when its air is kept at Ta for long."""
    p = params.zones[z]
    Tnb = params.building.get("Tnb", 20.0)
    M = np.array([[-(p["Ham"] + p["Hmw"]), p["Hmw"]], [p["Hmw"], -(p["Hmw"] + p["Hwo"] + p["Hwn"])]])
    rhs = -np.array([p["Ham"] * Ta, p["Hwo"] * tout + p["Hwn"] * Tnb])
    Tm, Tw = np.linalg.solve(M, rhs)
    return p["Ca"] * Ta + p["Cm"] * Tm + p["Cw"] * Tw


_stdout_lock = threading.Lock()


@contextlib.contextmanager
def _quiet_stdout():
    """HiGHS prints progress notes to the process's stdout even when told not to."""
    with _stdout_lock:
        try:
            fd = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):
            yield
            return
        sys.stdout.flush()
        saved = os.dup(fd)
        try:
            with open(os.devnull, "w") as null:
                os.dup2(null.fileno(), fd)
                yield
        finally:
            os.dup2(saved, fd)
            os.close(saved)


_solves = threading.local()  # the solves of the plan under way in this thread: [what, seconds, status, how]
log = logging.getLogger(__name__)


def _milp(c, integ, lb, ub, A, lo, hi, s: Settings, start=None, start_counts: bool = True):
    """One MILP. With HiGHS's own package: from a start ((indices, values) of integer variables,
    the rest found by HiGHS), and stopped once its plan has not improved for s.stall_s (most of
    a solve's time goes into proving a plan found early the best, which within the gap asked
    it seldom can). Without it, or should it fail: scipy's milp, from cold, to the time limit.
    Returns x (None without a plan), status (0 optimal, 1 time limit, 5 stopped early, else
    HiGHS's), fun, mip_gap, message, and how it started ("warm", "cold", "cold (no highspy)")."""
    if _highspy is not None:
        try:
            return _milp_highs(c, integ, lb, ub, A, lo, hi, s, start, start_counts)
        except Exception:  # never no plan for want of a start or a stop
            log.exception("highspy failed: solved with scipy instead")
    res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lo, hi),
               options={"time_limit": s.time_limit_s, "mip_rel_gap": s.mip_gap, "disp": False})
    return types.SimpleNamespace(x=res.x, status=res.status, fun=res.fun, mip_gap=getattr(res, "mip_gap", None),
                                 message=res.message, how="cold (no highspy)")


WARM_SKIPS_SUBMIPS = True


def _milp_highs(c, integ, lb, ub, A, lo, hi, s: Settings, start=None, start_counts: bool = True):
    hp = _highspy
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(s.time_limit_s))
    h.setOptionValue("mip_rel_gap", float(s.mip_gap))
    A = A.tocsc()
    n, m = len(c), A.shape[0]
    lp = hp.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, lb, ub
    lp.row_lower_, lp.row_upper_ = lo, hi
    lp.a_matrix_.format_ = hp.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    mip = bool(np.any(integ))
    if mip:
        lp.integrality_ = [hp.HighsVarType.kInteger if v else hp.HighsVarType.kContinuous for v in integ]
    h.passModel(lp)
    how = "cold"
    if mip and start is not None and len(start[0]):
        idx, val = start
        if h.setSolution(len(idx), np.asarray(idx, dtype=np.int32), np.asarray(val, dtype=float)) == hp.HighsStatus.kOk:
            how = "warm"  # HiGHS finds the rest, or drops it should it not fit
            if WARM_SKIPS_SUBMIPS:
                # from a plan already: no sub-MIPs searching for one (seconds each, between which
                # HiGHS does not look whether to stop, for hundredths of a percent)
                h.setOptionValue("mip_heuristic_run_rins", False)
                h.setOptionValue("mip_heuristic_run_rens", False)
    if mip and s.stall_s > 0:
        last = [None]  # when the plan last improved (a start that fits counts)
        # a plan asked for after a change (a window, an override): the plan before may no longer
        # be the one, so its start does not count, only what is found better than it (HiGHS
        # reports a start that fits first; one dropped makes the first found wait, which is safe)
        skip = [how == "warm" and not start_counts]

        def improved(e):
            if skip[0]:
                skip[0] = False
                return
            last[0] = e.data_out.running_time

        def stalled(e):
            if last[0] is not None and e.data_out.running_time - last[0] >= s.stall_s:
                e.interrupt()

        h.cbMipImprovingSolution.subscribe(improved)
        h.cbMipInterrupt.subscribe(stalled)
    h.run()
    ms = h.getModelStatus()
    sol, info = h.getSolution(), h.getInfo()
    found = sol.value_valid and info.primal_solution_status == 2  # a feasible plan
    status = {hp.HighsModelStatus.kOptimal: 0, hp.HighsModelStatus.kTimeLimit: 1,
              hp.HighsModelStatus.kInterrupt: 5}.get(ms, 4)
    return types.SimpleNamespace(x=np.array(sol.col_value) if found else None, status=status,
                                 fun=info.objective_function_value if found else math.inf,
                                 mip_gap=info.mip_gap if mip else 0.0, message=h.modelStatusToString(ms), how=how)


def outdoor_state(pr: Problem, mode: str) -> tuple[bool | None, float]:
    """The outdoor unit now, for its own minimum run and pause in this mode: whether it runs, and
    for how many minutes so. Running: since the AC units were last all off (from their history,
    else the longest any running one has run); off: since the last one stopped. None: it runs in
    the other mode (it may stop at once to switch, as a unit may)."""
    ac = [u for u in pr.units if u.kind == "ac"]
    here = [u for u in ac if u.on and (u.run_mode is None or u.run_mode == mode)]
    if here:
        return True, max(pr.outdoor_since_min or 0.0, max(u.since_min for u in here))
    if any(u.on for u in ac):
        return None, 1e9
    return False, min((u.since_min for u in ac), default=1e9)


def solve_mode(pr: Problem, mode: str, fix_on: dict[str, np.ndarray] | None = None,
               relax_airing: bool = False, what: str | None = None,
               start: dict[str, np.ndarray] | None = None, start_counts: bool = True) -> tuple[Plan | None, float]:
    """One MILP with the AC units in `mode`. Returns the plan and its objective.
    fix_on: the on/off of the first steps, as given (to compare plans that differ
    in something else); relax_airing: airing candidates as shares, an LP for them;
    what: what this solve is for, in the plan's list of solves (the mode by default);
    start: a plan to start from, each unit's share of every step (on where over half),
    held to what it may do now (its minimum run and pause, a lockout, a run asked for)."""
    t_start = time.time()
    s = pr.settings
    sys = pr.sys
    params, layout = sys.params, sys.layout
    N, n, nz = pr.N, sys.n, sys.nz
    dts = pr.dt_h
    tout = pr.dist[:, DIST.index("tout")]
    mats = _discretize_cached(sys, dts)
    U = pr.units
    nu = len(U)
    fine = (pr.t[:-1] - pr.t[0]) < s.binary_h * 3.6e6  # binary on/off; later: share of the step running
    sl_u, sl_d, sl_w = sys.cols()
    unit_col = {u.id: j for j, u in enumerate(layout.units)}
    zid = layout.zone_ids
    V, R = _Vars(), _Rows()
    st_idx, st_val = [], []  # the start: on/off of the on/off steps

    # states
    X = V.add((N + 1) * n, lb=-np.inf, ub=np.inf).reshape(N + 1, n)
    for i in range(n):
        V.lb[X[0, i]] = V.ub[X[0, i]] = float(pr.x0[i])

    # units
    Q, ON, ST, UB, sign, info = [], [], [], [], [], []
    for u in U:
        heats = u.kind == "heater" or mode == "heat"
        sgn = 1.0 if heats else -1.0
        lo, hi, el = unit_bounds(params, u, mode, tout, dts, s)
        tin = pr.comfort.get(u.zone, np.full(N, 21.0))
        el = 1.0 / cop(params, mode, tin, tout) if el is None else el
        allowed = np.ones(N, bool) if u.allowed is None else np.asarray(u.allowed, bool).copy()
        if u.kind == "ac" and mode not in u.modes:
            allowed[:] = False
        q = V.add(N, lb=0.0, ub=hi, c=pr.price * dts * el)
        on_ub = allowed.astype(float)
        on_lb = np.zeros(N)
        starts = (pr.t[:-1] - pr.t[0]) / MIN  # minutes from now to each step's start
        # each indoor unit on its own; the outdoor unit's own, below
        min_run, min_off = (s.indoor_min_run_min, s.indoor_min_off_min) if u.kind == "ac" else (s.heater_min_run_min, s.heater_min_off_min)
        mids = starts + dts * 30.0  # a minimum run or pause holds a step when it lasts past its middle
        # a run in the other mode is no run of this one: it may stop at once to switch
        running = u.on and (u.kind == "heater" or u.run_mode is None or u.run_mode == mode)
        if running and u.since_min < min_run:
            keep = mids < min_run - u.since_min
            blocked = np.flatnonzero(~allowed)
            if len(blocked):
                keep[blocked[0]:] = False  # a lockout ends the minimum run early
            on_lb[keep] = 1.0
        if not u.on and u.since_min < min_off:
            on_ub[mids < min_off - u.since_min] = 0.0
        if u.hold and allowed[0] and (running or not u.on):
            on_lb[0] = on_ub[0] = float(u.on)
        if u.forced is not None:  # asked to run: over lockouts, windows and the pause after a stop
            f = np.asarray(u.forced, float)
            on_ub = np.where(f > 0, 1.0, on_ub)
            on_lb = np.maximum(on_lb, np.where(fine, (f >= 0.5).astype(float), f))
        if fix_on is not None and u.id in fix_on:
            on_lb[fine] = on_ub[fine] = np.round(np.asarray(fix_on[u.id])[fine])
        on = np.concatenate([V.add(int(fine.sum()), lb=on_lb[fine], ub=on_ub[fine], integer=True),
                             V.add(int((~fine).sum()), lb=on_lb[~fine], ub=on_ub[~fine])])
        if start is not None and u.id in start and len(start[u.id]) == N:
            want = (np.asarray(start[u.id], float) > 0.5).astype(float)
            st_idx.append(on[fine])
            st_val.append(np.clip(want, on_lb, on_ub)[fine])
        st = V.add(N, lb=0.0, ub=1.0, c=s.indoor_start_cost if u.kind == "ac" else 0.0)
        for k in range(N):
            R.add([q[k], on[k]], [1.0, -hi[k]], hi=0.0)
            R.add([q[k], on[k]], [1.0, -lo[k]], lo=0.0)
            prev = None if k == 0 else on[k - 1]
            if prev is None:
                R.add([st[k], on[k]], [1.0, -1.0], lo=-float(u.on))
            else:
                R.add([st[k], on[k], prev], [1.0, -1.0, 1.0], lo=0.0)
            # minimum run and off time after a switch at k
            for j in range(k + 1, N):
                if starts[j] - starts[k] >= min_run:
                    break
                if prev is None:
                    R.add([on[j], on[k]], [1.0, -1.0], lo=-float(u.on))
                else:
                    R.add([on[j], on[k], prev], [1.0, -1.0, 1.0], lo=0.0)
            for j in range(k + 1, N):
                if starts[j] - starts[k] >= min_off:
                    break
                if prev is None:
                    R.add([on[k], on[j]], [-1.0, 1.0], hi=1.0 - float(u.on))
                else:
                    R.add([prev, on[k], on[j]], [1.0, -1.0, 1.0], hi=1.0)
        Q.append(q)
        ON.append(on)
        ST.append(st)
        UB.append(on_ub)
        sign.append(sgn)
        info.append((u, lo, hi, el))

    # The outdoor unit is shared: its capacity, a base draw whenever any AC runs,
    # an extra that grows with the square of the total heat (convex, so exact in
    # pieces), and an electric limit for all of it.
    ac = [j for j, u in enumerate(U) if u.kind == "ac"]
    extra_vars, extra_slope, ostart, lag_kwh = [], None, None, 0.0
    if ac:
        qmax = params.plant.get("Qmax", 7.0)
        cap = qmax * (capacity_factor(params, tout) if mode == "heat" else np.full(N, 0.9))
        base_kw = plant_base(params)
        kq = params.plant.get("kq", 0.0)
        pmax = params.plant.get("Pmax")
        anyon = V.add(N, lb=0.0, ub=1.0, c=base_kw * pr.price * dts)
        # a start of the outdoor unit draws a little energy of its own (the spike when it comes on)
        e_start = params.plant.get("Estart", 0.0)
        # and while it comes up, the units blow little: longer than when one joins it running
        # (that part is in each unit's start, below); the heat missed is made up later, so it
        # is priced as the electricity for it
        extra_lag = max(0.0, params.plant.get("lag_out", 0.0) - params.plant.get("lag_in", 0.0))
        q_first = float(np.mean([info[j][1].mean() for j in ac]))  # a unit's heat at its lowest level
        lag_kwh = q_first * extra_lag / 60.0 / cop(params, mode, np.full(N, 21.0), tout)
        # its starts (the compressor's wear, the spike, the warm-up) and stops
        ostart = V.add(N, lb=0.0, ub=1.0, c=s.start_cost + (e_start + lag_kwh) * pr.price)
        ostop = V.add(N, lb=0.0, ub=1.0)
        # It runs exactly while some AC unit does (in the on/off steps), and has its own minimum run
        # and pause: within a run the indoor units may take turns, in a pause none starts.
        starts = (pr.t[:-1] - pr.t[0]) / MIN
        mids = starts + dts * 30.0
        out_on, out_since = outdoor_state(pr, mode)
        can = np.any([UB[j] > 0 for j in ac], axis=0)  # some AC unit may run in the step
        asked = np.any([np.zeros(N, bool) if U[j].forced is None else np.asarray(U[j].forced, float) > 0 for j in ac], axis=0)
        if out_on and out_since < s.min_run_min:
            keep = mids < s.min_run_min - out_since
            if (~can).any():
                keep[np.flatnonzero(~can)[0]:] = False  # none may run (a lockout): the run ends early
            for k in np.flatnonzero(keep):
                V.lb[anyon[k]] = 1.0
        if out_on is False and out_since < s.min_off_min:
            for k in np.flatnonzero((mids < s.min_off_min - out_since) & ~asked):  # a unit asked to run starts anyway
                V.ub[anyon[k]] = 0.0
        # a run in the other mode is no run of this one: on in this one is a start
        ran, was = (1.0 if out_on else 0.0), (0.0 if out_on is False else 1.0)
        for k in range(N):
            R.add([anyon[k]] + [ON[j][k] for j in ac], [1.0] + [-1.0] * len(ac), hi=0.0)
            if k == 0:
                R.add([ostart[0], anyon[0]], [1.0, -1.0], lo=-ran)
                R.add([ostop[0], anyon[0]], [1.0, 1.0], lo=was)
            else:
                R.add([ostart[k], anyon[k], anyon[k - 1]], [1.0, -1.0, 1.0], lo=0.0)
                R.add([ostop[k], anyon[k - 1], anyon[k]], [1.0, -1.0, 1.0], lo=0.0)
            # on if started within its minimum run, off if stopped within its pause (unless a unit is
            # asked to run): the starts or stops in that time summed, which bounds the plan tighter
            # than each start and step on its own, and solves sooner
            i0 = int(np.searchsorted(starts, starts[k] - s.min_run_min, side="right"))
            R.add([anyon[k]] + [ostart[i] for i in range(i0, k + 1)], [1.0] + [-1.0] * (k + 1 - i0), lo=0.0)
            if not asked[k]:
                i0 = int(np.searchsorted(starts, starts[k] - s.min_off_min, side="right"))
                R.add([anyon[k]] + [ostop[i] for i in range(i0, k + 1)], [1.0] * (k + 2 - i0), hi=1.0)
        if kq > 0:  # in pieces up to the most the outdoor unit can make (1.2: its most in the mild)
            edges = np.array(EXTRA_EDGES[:-1] + (max(EXTRA_EDGES[-1], float(np.ceil(1.2 * qmax))),))
            extra_slope = kq * (edges[1:] ** 2 - edges[:-1] ** 2) / np.diff(edges)  # kW of electricity per kW of heat
        for k in range(N):
            R.add([Q[j][k] for j in ac], [1.0] * len(ac), hi=float(cap[k]))
            for j in ac:
                R.add([anyon[k], ON[j][k]], [1.0, -1.0], lo=0.0)
            cols, vals = [anyon[k]], [base_kw]  # the electricity of the step, for the limit
            for j in ac:
                cols.append(Q[j][k])
                vals.append(float(info[j][3][k]))
            if extra_slope is not None:
                seg = V.add(len(extra_slope), lb=0.0, ub=np.diff(edges), c=extra_slope * pr.price[k] * dts[k])
                extra_vars.append(seg)
                R.add(list(seg) + [Q[j][k] for j in ac], [1.0] * len(seg) + [-1.0] * len(ac), lo=0.0, hi=0.0)
                cols += list(seg)
                vals += list(extra_slope)
            if pmax:
                R.add(cols, vals, hi=float(pmax))

    # airing: which candidates, how many a day, apart enough; the window zones' units stay off meanwhile
    AIR, air_open, air_soft = [], {}, {}  # step -> [(candidate, share of the step open)]; step -> [candidates aired or just after]
    if pr.airing is not None and sys.nw and pr.airing.cand:
        A = pr.airing
        AIR = V.add(len(A.cand), lb=0.0, ub=1.0)
        if not relax_airing:
            for i in A.groups[0][0]:
                V.integ[AIR[i]] = 1
        for idx, count in A.groups:
            R.add([AIR[i] for i in idx], [1.0] * len(idx), lo=float(count), hi=float(count))
        # at most one in any stretch of min_gap: much tighter than pairs, and so much faster
        starts = np.array([a for a, _ in A.cand], float)
        for i in range(len(A.cand)):
            near = np.flatnonzero((starts >= starts[i]) & (starts < starts[i] + A.min_gap_ms))
            if len(near) > 1:
                R.add([AIR[j] for j in near], [1.0] * len(near), hi=1.0)
        for c, (a, b) in enumerate(A.cand):
            for k in range(N):
                ov = (min(b, pr.t[k + 1]) - max(a, pr.t[k])) / (pr.t[k + 1] - pr.t[k])
                if ov > 1e-6:
                    air_open.setdefault(k, []).append((c, ov))
                if pr.t[k + 1] > a and pr.t[k + 1] <= b + 30 * MIN:  # its end of step falls in it, or soon after
                    air_soft.setdefault(k, []).append(c)
        win_units = [j for j, u in enumerate(U) if u.zone in A.tref]
        for k, opens in air_open.items():
            for c, ov in opens:
                for j in win_units:
                    if not _forced_at(U[j], k):  # a unit asked to run runs, windows or not
                        R.add([ON[j][k], AIR[c]], [1.0, ov], hi=1.0)

    # venting: the windows open while the outside air cools (or warms) for less than the units
    VENT = []
    if pr.venting is not None and sys.nw:
        vt = pr.venting
        lb = np.minimum(np.asarray(vt.open_now, float), np.asarray(vt.allowed, float))
        VENT = np.concatenate([V.add(int(fine.sum()), lb=lb[fine], ub=np.asarray(vt.allowed, float)[fine], integer=True),
                               V.add(int((~fine).sum()), lb=lb[~fine], ub=np.asarray(vt.allowed, float)[~fine])])
        vopen = V.add(N, lb=0.0, ub=1.0, c=vt.hassle)
        win_units = [j for j, u in enumerate(U) if u.zone in vt.tref]
        for k in range(N):
            if k == 0:
                R.add([vopen[0], VENT[0]], [1.0, -1.0], lo=-float(vt.open_now[0] > 0))
            else:
                R.add([vopen[k], VENT[k], VENT[k - 1]], [1.0, -1.0, 1.0], lo=0.0)
            for j in win_units:  # no unit runs against open windows (unless asked to run)
                if not _forced_at(U[j], k):
                    R.add([ON[j][k], VENT[k]], [1.0, 1.0], hi=1.0)
            for c, ov in air_open.get(k, []):  # an airing is not on top of it
                R.add([VENT[k], AIR[c]], [1.0, ov], hi=1.0)

    # dynamics
    lag_in = params.plant.get("lag_in", 0.0)
    wz = [layout.zone_index(z) for z in layout.window_zones]
    for k in range(N):
        Ad, Bd = mats[k]
        d = pr.dist[k]
        free = Bd[:, sl_d] @ d
        if sys.nw:
            free = free + Bd[:, sl_w] @ (pr.window[k] * (tout[k] - pr.x0[wz]))
        for i in range(n):
            cols = [X[k + 1, i]] + list(X[k])
            vals = [1.0] + list(-Ad[i])
            for j, u in enumerate(U):
                b = Bd[i, sl_u.start + unit_col[u.id]]
                if b:
                    cols.append(Q[j][k])
                    vals.append(-b * sign[j])
                    if u.kind == "ac" and lag_in > 0:  # its first minutes after coming on: little heat
                        cols.append(ST[j][k])
                        vals.append(b * sign[j] * float(info[j][1][k]) * lag_in / 60.0 / dts[k])
            if len(VENT):  # open to cool: Hw (Tout - Ta), Ta as reckoned
                coef = sum(Bd[i, sl_w.start + jw] * (tout[k] - pr.venting.tref[z][k]) for jw, z in enumerate(layout.window_zones)
                           if z in pr.venting.tref)
                if coef:
                    cols.append(VENT[k])
                    vals.append(-coef)
            for c, ov in air_open.get(k, []):  # an open window: Hw (Tout - Ta), Ta taken as the reference
                coef = sum(Bd[i, sl_w.start + jw] * ov * (1.0 - pr.window[k, jw]) * (tout[k] - pr.airing.tref[z][k])
                           for jw, z in enumerate(layout.window_zones) if z in pr.airing.tref)
                if coef:
                    cols.append(AIR[c])
                    vals.append(-coef)
            R.add(cols, vals, lo=float(free[i]), hi=float(free[i]))

    # comfort
    seg_vars = []
    seg_zone: dict[str, list[int]] = {}
    for z, Tc in pr.comfort.items():
        i = zid.index(z)
        for k in range(N):
            f = pr.functions[z][k]
            for side, sgn in ((f.below, 1.0), (f.above, -1.0)):
                segs = side.segments()
                cols, vals = [X[k + 1, i]], [sgn]
                for length, slope in segs:
                    v = V.add(1, lb=0.0, ub=np.inf if length is None else length, c=slope * dts[k])[0]
                    cols.append(v)
                    vals.append(1.0)
                    seg_vars.append(v)
                    seg_zone.setdefault(z, []).append(v)
                # below: Ta + sum >= Tc ; above: -Ta + sum >= -Tc
                if sgn > 0 and len(AIR) and z in pr.airing.tref:  # aired and the half hour after: too cold is the point
                    for c in air_soft.get(k, []):
                        cols.append(AIR[c])
                        vals.append(10.0)
                R.add(cols, vals, lo=float(sgn * Tc[k]))

    # heat missing at the end, valued at a cheap price
    q_price = float(np.quantile(pr.price, s.terminal_quantile))
    term_vars = []
    tail = tout[-min(N, 24):].mean()
    for z, Tc in pr.comfort.items():
        i = zid.index(z)
        p = params.zones[z]
        has_ac = any(u.zone == z and u.kind == "ac" for u in U)
        per_kwh = q_price / (float(cop(params, mode, np.array(Tc[-1]), np.array(tout[-1]))) if has_ac else 1.0)
        if mode == "cool" and not has_ac:
            continue
        # the store the room's function at the end asks for: frost protection or relaxed
        # ask for less than the comfort temperature (a weekend office is not to be stocked up)
        f_end = pr.functions[z][-1]
        t_end = float(Tc[-1]) - (f_end.below.deadband if mode == "heat" else -f_end.above.deadband)
        ref = steady_store(params, z, t_end, float(tail))
        D = V.add(1, lb=0.0, c=per_kwh)[0]
        term_vars.append(D)
        sgn = 1.0 if mode == "heat" else -1.0
        # heat: D >= ref - store ; cool: D >= store - ref
        R.add([D, X[N, i], X[N, nz + i], X[N, 2 * nz + i]], [1.0, sgn * p["Ca"], sgn * p["Cm"], sgn * p["Cw"]],
              lo=sgn * ref)

    vals = np.array(R.v)
    vals[np.abs(vals) < 1e-9] = 0.0  # far couplings in the step matrices: numerically nothing
    A = coo_matrix((vals, (R.r, R.c)), shape=(len(R.lo), V.n)).tocsr()
    A.eliminate_zeros()
    warm = (np.concatenate(st_idx), np.concatenate(st_val)) if st_idx and s.warm_start else None
    with _quiet_stdout():
        res = _milp(np.array(V.c), np.array(V.integ), np.array(V.lb), np.array(V.ub), A, np.array(R.lo), np.array(R.hi),
                    s, warm, start_counts)
    seconds = time.time() - t_start
    status = {0: "optimal", 1: "time limit", 5: "stopped early"}.get(res.status, res.message)
    solves = getattr(_solves, "log", None)
    if solves is not None:
        solves.append([what or mode, round(seconds, 2), status if res.x is not None else f"{status}, nothing found", res.how])
    if res.x is None:
        return None, math.inf
    x = res.x
    temps = x[X[:, :nz].ravel()].reshape(N + 1, nz)
    share = {u.id: np.clip(x[ON[j]], 0.0, 1.0) for j, u in enumerate(U)}
    on = {u.id: share[u.id] > 0.01 for u in U}
    air_share = x[AIR] if len(AIR) else np.zeros(0)
    aired = []
    for idx, count in (pr.airing.groups if len(AIR) else []):
        took = []  # the largest shares, apart enough (the first day's are whole already)
        for i in sorted(idx, key=lambda i: -air_share[i]):
            if len(took) < count and all(abs(pr.airing.cand[i][0] - pr.airing.cand[j][0]) >= pr.airing.min_gap_ms for j in took):
                took.append(i)
        aired += [pr.airing.cand[i] for i in sorted(took)]
    heat = {u.id: sign[j] * x[Q[j]] * on[u.id] for j, u in enumerate(U)}
    electric = np.zeros(N)
    ac_electric = np.zeros(N)
    energy = 0.0
    for j, (u, lo, hi, el) in enumerate(info):
        e = x[Q[j]] * el * on[u.id]
        electric += e
        if j in ac:
            ac_electric += e
        energy += float(np.sum(e * pr.price * dts))
    cop_steps = None
    if ac:
        sb = plant_base(params) * np.max([share[U[j].id] for j in ac], axis=0)
        if extra_vars:
            sb = sb + np.array([float(np.dot(x[seg], extra_slope)) for seg in extra_vars])
        if ostart is not None:  # a start's energy, as power over its step
            sb = sb + params.plant.get("Estart", 0.0) * np.clip(x[ostart], 0.0, 1.0) / dts
        electric += sb
        ac_electric += sb
        energy += float(np.sum(sb * pr.price * dts))
        ac_heat = np.sum([np.abs(heat[U[j].id]) for j in ac], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            cop_steps = np.where((ac_heat > 0.05) & (ac_electric > 1e-6), ac_heat / ac_electric, np.nan)
    starts_cost = float(sum(np.dot(x[ST[j]], V.c[ST[j][0]:ST[j][-1] + 1]) for j in range(nu)))
    if ac and ostart is not None:  # the outdoor unit's: its wear, and its warm-up as the electricity to make it up
        starts_cost += float(np.dot(np.clip(x[ostart], 0.0, 1.0), s.start_cost + lag_kwh * pr.price))
    comfort_cost = float(np.dot(x[seg_vars], np.array(V.c)[seg_vars])) if seg_vars else 0.0
    term_cost = float(np.dot(x[term_vars], np.array(V.c)[term_vars])) if term_vars else 0.0
    plan = Plan(
        mode=mode, t=pr.t, on=on, share=share, heat=heat,
        temp={z: temps[:, i] for i, z in enumerate(zid)},
        comfort={z: np.asarray(v, float) for z, v in pr.comfort.items()},
        electric=electric, price=pr.price,
        cost={"energy": energy, "comfort": comfort_cost, "starts": starts_cost, "terminal": term_cost,
              "total": energy + comfort_cost + starts_cost + term_cost},
        status=status, seconds=seconds, gap=getattr(res, "mip_gap", None),
        comfort_cost={z: float(np.dot(x[v], np.array(V.c)[v])) for z, v in seg_zone.items()},
        airing=aired, airing_share=air_share, vent=np.clip(x[VENT], 0.0, 1.0) if len(VENT) else None, cop=cop_steps,
    )
    return plan, float(res.fun)


def free_run(pr: Problem) -> np.ndarray:
    """Air temperatures (N+1, nz) with every unit off."""
    sys = pr.sys
    mats = _discretize_cached(sys, pr.dt_h)
    sl_u, sl_d, sl_w = sys.cols()
    tout = pr.dist[:, DIST.index("tout")]
    wz = [sys.layout.zone_index(z) for z in sys.layout.window_zones]
    x = pr.x0.astype(float).copy()
    out = [x[: sys.nz].copy()]
    for k in range(pr.N):
        Ad, Bd = mats[k]
        u = Bd[:, sl_d] @ pr.dist[k]
        if sys.nw:
            u = u + Bd[:, sl_w] @ (pr.window[k] * (tout[k] - pr.x0[wz]))
        x = Ad @ x + u
        out.append(x[: sys.nz].copy())
    return np.array(out)


def candidate_modes(pr: Problem) -> list[str]:
    s = pr.settings.season
    if s in ("heat", "cool"):
        return [s]
    T = free_run(pr)
    zid = pr.sys.layout.zone_ids
    ac_zones = {u.zone for u in pr.units if u.kind == "ac"}
    cold = warm = 0.0
    for z, Tc in pr.comfort.items():
        if z not in ac_zones:
            continue
        i = zid.index(z)
        for k in range(pr.N):
            f = pr.functions[z][k]
            dev = Tc[k] - T[k + 1, i]
            cold += f.below.cost(dev) * pr.dt_h[k]
            warm += f.above.cost(-dev) * pr.dt_h[k]
    tout = pr.dist[:, DIST.index("tout")]
    day = (pr.t[:-1] - pr.t[0]) < 24 * 3.6e6
    season_ok = {"heat": tout[day].min() < pr.settings.heat_below_outdoor,
                 "cool": tout[day].max() > pr.settings.cool_above_outdoor}
    modes = [m for m, c in (("heat", cold), ("cool", warm)) if c > 1e-6 and season_ok[m]]
    allowed = set().union(*[set(u.modes) for u in pr.units if u.kind == "ac"]) if ac_zones else {"heat"}
    modes = [m for m in modes if m in allowed]
    if not modes:
        modes = ["cool" if season_ok["cool"] and not season_ok["heat"] else "heat"]
        modes = [m for m in modes if m in allowed] or sorted(allowed)[:1]
    return modes


def airing_cost(pr: Problem, plan: Plan) -> float | None:
    """What the plan's airings add, heating back up included: the plan with and without
    them, both with the first steps switched as planned and nothing else left to chance,
    so no solver tolerance gets into the difference."""
    n = len(plan.airing)
    only = dataclasses.replace(pr.airing, cand=list(plan.airing), groups=[(list(range(n)), n)])
    _, w = solve_mode(dataclasses.replace(pr, airing=only), plan.mode, fix_on=plan.share, what="airing")
    _, wo = solve_mode(dataclasses.replace(pr, airing=None), plan.mode, fix_on=plan.share, what="airing")
    return w - wo if math.isfinite(w) and math.isfinite(wo) else None


def shift_start(prev_t: np.ndarray, prev_share: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A plan's share of each step, on another plan's steps (the plan before, moved on to now):
    each step takes the share of the step it starts in; past the plan's end, nothing."""
    prev_t = np.asarray(prev_t, dtype=float)
    i = np.searchsorted(prev_t, np.asarray(t[:-1], dtype=float), side="right") - 1
    ok = (i >= 0) & (i < len(prev_t) - 1)
    out = np.zeros(len(t) - 1)
    out[ok] = np.asarray(prev_share, float)[i[ok]]
    return out


def solve(pr: Problem, log: list | None = None, prev: Plan | None = None, start_counts: bool = True) -> Plan:
    """The cheapest plan over the modes that may run. log: each solve it took is added
    to it, [what for, seconds, status, how it started] (also when no plan comes of them).
    prev: the plan before, to start the solve in its mode from (Settings.warm_start);
    start_counts: whether that start alone may end a solve by Settings.stall_s (not for a plan
    asked for after a change, which must find something better first, or run as from cold)."""
    if log is None:
        return _solve(pr, prev, start_counts)
    _solves.log = log
    try:
        return _solve(pr, prev, start_counts)
    finally:
        _solves.log = None


def _solve(pr: Problem, prev: Plan | None = None, start_counts: bool = True) -> Plan:
    best, best_obj, objs = None, math.inf, {}
    for mode in candidate_modes(pr):
        start = None
        if prev is not None and prev.mode == mode and pr.settings.warm_start:
            start = {u.id: shift_start(prev.t, prev.share[u.id], pr.t) for u in pr.units if u.id in prev.share}
        plan, obj = solve_mode(pr, mode, start=start, start_counts=start_counts)
        objs[mode] = obj
        if plan is not None and obj < best_obj:
            best, best_obj = plan, obj
    if best is None and pr.airing is not None:  # airing as asked does not fit: plan without
        return _solve(dataclasses.replace(pr, airing=None), prev, start_counts)
    if best is None:
        raise RuntimeError("no feasible plan")
    best.alternatives = {m: o for m, o in objs.items() if m != best.mode}
    best = start_now_or_later(pr, best, best_obj)
    if pr.airing is not None and best.airing:
        best.airing_cost = airing_cost(pr, best)
    return best


def _forced_at(u: UnitSpec, k: int) -> bool:
    return u.forced is not None and float(np.asarray(u.forced)[k]) > 0


def start_window(pr: Problem) -> tuple[int, int]:
    """The on/off steps (how many), and the step from which a start counted whole is weighed:
    the latest from which a minimum run still fits in them (now, when they are hardly longer
    than one: with the default quarter of an hour, a start now). The longer minimum run, the
    outdoor unit's: with an indoor unit's shorter one, a start weighed a little ahead was put
    off again by the next plan."""
    s = pr.settings
    fine = (pr.t[:-1] - pr.t[0]) < s.binary_h * 3.6e6
    nf = int(fine.sum())
    if nf == 0 or nf >= pr.N:
        return nf, 0
    starts = (pr.t[:-1] - pr.t[0]) / MIN
    end = (pr.t[nf] - pr.t[0]) / MIN  # where the on/off steps end
    run = max(s.min_run_min, s.indoor_min_run_min)
    fits = np.flatnonzero(fine & (end - starts >= run - 1e-9))
    ks = int(fits[-1]) if len(fits) else 0
    return nf, (0 if starts[ks] < 5 else ks)


def start_now_or_later(pr: Problem, plan: Plan, obj: float) -> Plan:
    """A plan that has a unit off through the on/off steps but on right after them may only be
    putting off a start: after them a step is a share, and a start there is counted by its share,
    so a start a little later always looks cheaper than one within them, plan after plan. Weigh
    a start within them, a minimum run at their end (with the default quarter of an hour: now),
    counted whole, and take the cheaper."""
    s = pr.settings
    nf, ks = start_window(pr)
    fine = np.arange(pr.N) < nf
    soon = (pr.t[:-1] - pr.t[0]) < s.binary_h * 3.6e6 + 15 * MIN
    starts = (pr.t[:-1] - pr.t[0]) / MIN
    e_start = pr.sys.params.plant.get("Estart", 0.0)
    out_on, out_since = outdoor_state(pr, plan.mode)
    out_paused = out_on is False and starts[ks] < s.min_off_min - out_since  # no start before the outdoor unit's pause is over
    for u in pr.units:
        sh = plan.share[u.id]
        if u.kind != "ac" or u.forced is not None or nf == 0 or sh[:nf].max() > 0.5 or nf >= pr.N:
            continue
        later = [k for k in np.flatnonzero(soon & ~fine) if sh[k] > 0.05]
        if not later or sh[later[0]] > 0.99:
            continue
        allowed = np.ones(pr.N, bool) if u.allowed is None else np.asarray(u.allowed, bool)
        if (not allowed[ks:nf].all() or (not u.on and starts[ks] < s.indoor_min_off_min - u.since_min) or out_paused
                or plan.mode not in u.modes):
            continue
        k = later[0]
        # the part of the start not counted: the indoor unit's, and the outdoor unit's if it starts with it
        alone = not any(plan.share[x.id][k] > 0.5 for x in pr.units if x.kind == "ac" and x.id != u.id)
        discount = (1.0 - sh[k]) * (s.indoor_start_cost + (s.start_cost + e_start * float(pr.price[k]) if alone else 0.0))
        f = np.zeros(pr.N)
        f[ks:nf] = 1.0
        if u.hold:
            f[0] = 0.0  # the step under way stays as it is: from the next
        now = dataclasses.replace(u, forced=f)
        alt = dataclasses.replace(pr, units=[now if x.id == u.id else x for x in pr.units])
        # the other units' on/off held as the plan has them, only this run added: next to an LP,
        # seconds where a solve of all of them took half a minute; should that not do, all of them
        held = {x.id: (np.maximum(plan.share[x.id], f) if x.id == u.id else plan.share[x.id]) for x in pr.units}
        p2, o2 = solve_mode(alt, plan.mode, what=f"start {u.id} (others held)", fix_on=held)
        if p2 is None:
            p2, o2 = solve_mode(alt, plan.mode, what=f"start {u.id}", start=plan.share)
        if p2 is not None and o2 < obj + discount:
            p2.alternatives = plan.alternatives
            plan, obj = p2, o2
            pr = alt  # the next unit's trial keeps this one started
    return plan


def comfort_cost_of(temp: np.ndarray, Tc: np.ndarray, fns: list[ComfortFunction], dts: np.ndarray) -> float:
    """What the comfort part of the objective says about a temperature path
    (temp: (N+1,), using each step's end)."""
    c = 0.0
    for k in range(len(dts)):
        dev = Tc[k] - temp[k + 1]
        c += (fns[k].below.cost(dev) + fns[k].above.cost(-dev)) * dts[k]
    return c


def side_from(d: dict) -> Side:
    return Side(**d)
