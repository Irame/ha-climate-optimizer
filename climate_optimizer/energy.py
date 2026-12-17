"""What the units drew, as measured, against what the day's first plan expected.

The outdoor unit's phase carries other loads too (a fridge, the oven). What the units drew is the
phase while some AC unit runs, and for `AFTER_MIN` after the last one stops (the outdoor unit may
melt its coil once more, its fan runs on), less what the phase draws at that hour of the day with
every unit off; never more than the learned electric limit, where training saw the unit reach it
(above that, it is another load). With every unit off longer, nothing is counted. The heaters
count from their plugs."""

from __future__ import annotations

import bisect
import time
from datetime import datetime, timedelta

import numpy as np

from .collector import tracked_entities
from .model.dataset import build_grid, parse_rows

AFTER_MIN = 10  # after the last unit stops, still the units'
LIMIT_SEEN_H = 0.5  # the electric limit caps the measured once training saw the unit at it this long (as the Model page says "reached")
PROFILE_DAYS = 14  # the other loads' profile, from this many days
PROFILE_TTL_S = 6 * 3600


def electric_cap(p) -> float | None:
    """The learned electric limit, where training saw the unit reach it; else None (not reached,
    the limit is only at least that)."""
    try:
        _, params = p.model()
    except Exception:
        return None
    pmax = (params.plant or {}).get("Pmax") if params is not None else None
    seen = (((p.report or {}).get("plant") or {}).get("hours_at_limit")) or 0.0
    return float(pmax) if pmax and seen >= LIMIT_SEEN_H else None


def hours_of_day(g, tz) -> np.ndarray:
    return np.array([datetime.fromtimestamp(t / 1000, tz).hour for t in g.t], dtype=int)


def any_running(g, layout) -> np.ndarray:
    ac = [u.id for u in layout.ac_units]
    return np.max([g.unit_running(u) for u in ac], axis=0) if ac else np.zeros(g.K)


def other_profile(g, layout, hod: np.ndarray) -> np.ndarray:
    """What the phase draws with every unit off, by hour of the day (kW); the mean of all such
    times for an hour seen less than an hour."""
    off = (any_running(g, layout) < 0.01) & np.isfinite(g.phase)
    overall = float(np.nanmean(g.phase[off])) if off.any() else 0.0
    return np.array([float(np.nanmean(g.phase[off & (hod == h)])) if (off & (hod == h)).sum() >= 12 else overall
                     for h in range(24)])


def units_kw(g, layout, prof: np.ndarray, hod: np.ndarray, cap: float | None, after_min: float = AFTER_MIN) -> np.ndarray:
    """The AC units' draw per step (kW): the phase less the other loads' profile while some unit
    runs or ran within `after_min`, at most `cap`; 0 otherwise, NaN where the phase is unknown."""
    on = any_running(g, layout) > 0.01
    after = on.copy()
    for k in range(1, int(round(after_min / g.step_min)) + 1):
        after[k:] |= on[:-k]
    kw = np.clip(g.phase - prof[hod], 0.0, np.inf if cap is None else cap)
    return np.where(np.isfinite(g.phase), np.where(after, kw, 0.0), np.nan)


def profile(s, layout, hod_tz) -> np.ndarray | None:
    """The other loads' profile over the last fortnight, kept a few hours (a short history has too
    few hours with every unit off to tell)."""
    cache = s.__dict__.setdefault("_energy_profile", {})
    key = (s.cfgs.config.model_dump_json(), int(time.time() // PROFILE_TTL_S))
    if cache.get("key") == key:
        return cache["prof"]
    p = s.planner
    now = int(time.time() * 1000)
    start = int(now - PROFILE_DAYS * 864e5)
    try:
        ex = s.store.export(tracked_entities(s.cfgs.config.mapping), start, now, s.collector.meta, {**p.location(), "tz": str(hod_tz)})
        g = build_grid(parse_rows(ex), layout, p.mapping(), start=start, min_hours=1)
    except ValueError:
        return None
    prof = other_profile(g, layout, hours_of_day(g, hod_tz))
    cache.update(key=key, prof=prof)
    return prof


def energy_days(s, days: int) -> list[dict]:
    """Per day: the units' electricity as the day's first plan expected it, and as measured (see
    the module), hour by hour."""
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
    meas = {}  # hour -> [units' phase, heaters, left out (kWh), steps, € and kWh priced]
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
        hod = hours_of_day(g, tz)
        units = units_kw(g, layout, other_profile(g, layout, hod), hod, electric_cap(p))
        heat = sum(g.heater_kw.values()) if g.heater_kw else np.zeros(g.K)
        for k in range(g.K):
            if g.t[k] < start or not np.isfinite(g.phase[k]):
                continue
            a = datetime.fromtimestamp(g.t[k] / 1000, tz)
            h = int(a.replace(minute=0, second=0, microsecond=0).timestamp() * 1000)
            m = meas.setdefault(h, [0.0, 0.0, 0.0, 0, 0.0, 0.0])
            hk = float(np.nan_to_num(heat[k]))
            m[0] += float(units[k]) * g.dt_h
            m[1] += hk * g.dt_h
            m[2] += max(0.0, float(g.phase[k]) - float(units[k])) * g.dt_h
            m[3] += 1
            pk = price_at(g.t[k])
            if pk is not None:  # each step at its own price
                w = (float(units[k]) + hk) * g.dt_h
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
            units_h = m[0] + m[1] if whole else None
            planned = (f or {}).get("hours", {}).get(str(h))
            hp = hour_price(h)
            paid = m[4] / m[5] if whole and m[5] > 1e-9 else hp  # what the hour's use paid on average
            rows.append([h, planned, None if units_h is None else round(units_h, 4), hp, paid])
        covered = [r for r in rows if r[1] is not None and r[2] is not None]
        measured = [r for r in rows if r[2] is not None]
        out.append({
            "date": d.isoformat(), "start": rows[0][0] if rows else None,
            "forecast_made": (f or {}).get("made"),
            "planned_kwh": round(sum(r[1] for r in covered), 3) if covered else None,  # the hours both have
            "measured_kwh": round(sum(r[2] for r in covered), 3) if covered else None,
            "planned_day_kwh": round(sum((f or {}).get("hours", {}).values()), 3) if f else None,
            "planned_day_eur": round(float(f["eur"]), 3) if f and f.get("eur") is not None else None,
            "measured_day_kwh": round(sum(r[2] for r in measured), 3) if measured else None,
            "measured_hours": len(measured), "compared_hours": len(covered),
            "planned_eur": round(sum(r[1] * r[3] for r in covered if r[3] is not None), 3) if covered else None,
            "measured_eur": round(sum(r[2] * r[4] for r in measured if r[4] is not None), 3) if measured else None,
            "other_kwh": round(sum(other_h.get(r[0], 0.0) for r in rows), 3),
            "hours": rows,
        })
    return out
