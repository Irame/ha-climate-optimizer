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
            "measured_eur": round(sum(r[2] * r[4] for r in measured if r[4] is not None), 3) if any(r[4] is not None for r in measured) else None,
            "other_kwh": round(sum(other_h.get(r[0], 0.0) for r in rows), 3),
            "hours": rows,
        })
    return out


# ---- kept per day, for the months and years --------------------------------------------------
DAILY = "energy_daily"  # {"YYYY-MM-DD": day_record}: not pruned with the rows
METHOD = 2  # how the measured figures are reckoned: a day kept by an older way is reckoned anew while its rows last
RECHECK_DAYS = 3  # the last days are reckoned anew each time (late readings, a backfill)


def day_record(d: dict) -> dict:
    """A day from energy_days, as kept: the whole day expected and measured (kWh, €), the same over
    the hours both have, how many hours were measured and how many the day has."""
    return {"exp": d["planned_day_kwh"], "exp_eur": d["planned_day_eur"],
            "meas": d["measured_day_kwh"], "meas_eur": d["measured_eur"],
            "exp_c": d["planned_kwh"], "meas_c": d["measured_kwh"], "hc": d["compared_hours"],
            "h": d["measured_hours"], "n": len(d["hours"]), "v": METHOD}


def snapshot(s) -> int:
    """Keep each finished day's figures before its rows are pruned: every day the rows still cover,
    the last few anew, and any kept by an older way. A day the rows now cover less of than when it
    was kept stays as kept. Returns how many days were written."""
    tz = s.planner.tz()
    today = datetime.now(tz).date()
    kept = s.store.get(DAILY) or {}
    days = s.cfgs.config.history_days + 6  # the rows' days (pruned after history_days + 5) and today
    changed = 0
    for d in energy_days(s, days):
        day = datetime.fromisoformat(d["date"]).date()
        if day >= today or (d["measured_day_kwh"] is None and d["planned_day_kwh"] is None):
            continue
        old = kept.get(d["date"])
        if old and old.get("v") == METHOD and (today - day).days > RECHECK_DAYS:
            continue
        if old and d["measured_hours"] < (old.get("h") or 0):
            continue  # its first hours pruned already
        rec = day_record(d)
        if rec != old:
            kept[d["date"]] = rec
            changed += 1
    if changed:
        s.store.put(DAILY, kept)
    return changed


def _month(key: str) -> tuple[int, int]:
    y, m = key[:7].split("-")
    return int(y), int(m)


def _add(acc: dict, r: dict) -> None:
    for k in ("exp", "exp_eur", "meas", "meas_eur", "exp_c", "meas_c"):
        if r.get(k) is not None:
            acc[k] = (acc.get(k) or 0.0) + r[k]
    for k in ("hc", "h", "n"):
        acc[k] = acc.get(k, 0) + (r.get(k) or 0)
    # days counted: a day's record is one; a bar's, its own count
    acc["days"] = acc.get("days", 0) + r.get("days", 1)
    acc["exp_days"] = acc.get("exp_days", 0) + r.get("exp_days", int(r.get("exp") is not None))
    acc["meas_days"] = acc.get("meas_days", 0) + r.get("meas_days", int(r.get("meas") is not None))


def _rounded(acc: dict) -> dict:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in acc.items()}


def bars(kept: dict, today_rec: dict | None, today, view: str, at: str | None) -> dict:
    """The bars of a month (a day each), a year (a month each) or all years (a year each), from the
    days kept and today so far. at: "YYYY-MM" for a month, "YYYY" for a year; else the current one."""
    days = dict(kept)
    if today_rec is not None:
        days[today.isoformat()] = {**today_rec, "so_far": True}
    first = min(days) if days else today.isoformat()
    fy, fm = _month(first)
    out: dict = {"view": view, "today": today.isoformat(), "first": first[:10]}
    bars_: list[dict] = []
    if view == "year":
        y = int(at) if at and at.isdigit() else today.year
        y = min(max(y, fy), today.year)
        for m in range(1, 13):
            acc: dict = {"key": f"{y:04d}-{m:02d}"}
            for k, r in days.items():
                if k.startswith(acc["key"]):
                    _add(acc, r)
            acc["so_far"] = (y, m) == (today.year, today.month)
            bars_.append(_rounded(acc))
        out.update(at=f"{y:04d}", prev=f"{y - 1:04d}" if y > fy else None, next=f"{y + 1:04d}" if y < today.year else None)
    elif view == "all":
        for y in range(fy, today.year + 1):
            acc = {"key": f"{y:04d}"}
            for k, r in days.items():
                if k.startswith(acc["key"]):
                    _add(acc, r)
            acc["so_far"] = y == today.year
            bars_.append(_rounded(acc))
        out.update(at=None, prev=None, next=None)
    else:
        out["view"] = "month"
        try:
            y, m = _month(at) if at else (today.year, today.month)
        except ValueError:
            y, m = today.year, today.month
        if (y, m) > (today.year, today.month):
            y, m = today.year, today.month
        if (y, m) < (fy, fm):
            y, m = fy, fm
        d = datetime(y, m, 1).date()
        while d.month == m:
            k = d.isoformat()
            acc = {"key": k}
            if k in days:
                _add(acc, days[k])
                acc["so_far"] = bool(days[k].get("so_far"))
            bars_.append(_rounded(acc))
            d += timedelta(days=1)
        pm, nm = (y, m - 1) if m > 1 else (y - 1, 12), (y, m + 1) if m < 12 else (y + 1, 1)
        out.update(at=f"{y:04d}-{m:02d}", prev=f"{pm[0]:04d}-{pm[1]:02d}" if pm >= (fy, fm) else None,
                   next=f"{nm[0]:04d}-{nm[1]:02d}" if nm <= (today.year, today.month) else None)
    total: dict = {}
    for b in bars_:
        if b.get("days"):
            _add(total, b)
    out["bars"] = bars_
    out["total"] = _rounded(total)
    return out
