"""The outdoor unit's defrosts, from what the store recorded: found in the phase by the minute
(model/defrost.py), and the frost on its coil, as it was and as the plan will grow it (model/frost.py)."""

from __future__ import annotations

import numpy as np

from .model import frost
from .model.dataset import ENERGY_UNITS, _unit_w, is_counter
from .planner import ac_running

MIN = 60_000


def minute_steps(store, eid: str | None, t: np.ndarray, end: int, scale: float = 1.0, fresh_min: float = 5,
                 age: bool = False):
    """A numeric sensor's minute means at the minute starts t, the last one before each if it is at
    most fresh_min old; NaN where none. age: also how old each was (minutes; inf where none)."""
    out = np.full(len(t), np.nan)
    old = np.full(len(t), np.inf)
    if eid and len(t) and (s := store.series(eid, int(t[0]), int(end))) is not None:
        st, sv = s
        i = np.searchsorted(st, t, side="right") - 1
        a = np.where(i >= 0, (t - st[np.clip(i, 0, None)]) / MIN, np.inf)
        ok = a < fresh_min
        out[ok] = sv[i[ok]] * scale
        old = a
    return (out, old) if age else out


def _weather_at(store, w: str | None, t: np.ndarray, end: int, col: int) -> np.ndarray:
    out = np.full(len(t), np.nan)
    if w and len(t) and (rows := store.rows(w, int(t[0]), int(end))):
        wt = np.array([float(r[0]) for r in rows])
        wv = np.array([float(r[col]) if len(r) > col and isinstance(r[col], (int, float)) else np.nan for r in rows])
        i = np.searchsorted(wt, t, side="right") - 1
        out = np.where(i >= 0, wv[np.clip(i, 0, None)], np.nan)
    return out


def minutes(store, mapping: dict, meta: dict, layout, start: int, end: int) -> dict:
    """One-minute steps from start to end: "t" minute starts (ms), "kw" the outdoor unit's phase less
    the plugs measured on it, "known" where that was read by the minute (a defrost can be told only
    there), "run" some AC unit heating (its proxy says so), "tout" the outside temperature (the
    weather's: no sun on it), "unit_t" the outdoor unit's thermometer (NaN without), "e_air" the
    outside air's vapour pressure (hPa: the hygrometer outside with the thermometer it sits with, or
    the weather's humidity; a usual humidity where neither is known)."""
    t = np.arange(int(start // MIN * MIN), int(end), MIN, dtype=float)
    ph = mapping.get("phase")
    if ph and is_counter(meta, ph):  # a meter: what it counted each minute, as power
        r, a = minute_steps(store, ph, np.append(t, t[-1] + MIN) if len(t) else t, end + MIN,
                            ENERGY_UNITS.get(str((meta.get(ph) or {}).get("unit") or "").lower(), 1.0), age=True)
        kw = np.diff(r) * 60.0 if len(t) else r
        kw[kw < 0] = np.nan  # the meter was reset
        a = a[:-1] if len(t) else a
    else:
        kw, a = minute_steps(store, ph, t, end, _unit_w(meta, ph) if ph else 1.0, age=True)
    known = np.isfinite(kw) & (a <= 1.5)  # five-minute statistics (from before it was kept by the minute) hide a defrost
    for e in mapping.get("phase_subtract") or []:  # a computer on a plug: not the outdoor unit
        if e and e != ph:
            kw = kw - np.nan_to_num(minute_steps(store, e, t, end, _unit_w(meta, e)))
    run = ac_running(store, mapping, layout, t, ("heating", "preheating", "defrosting")) if len(t) else np.zeros(0, bool)
    w = mapping.get("weather")
    tout = _weather_at(store, w, t, end, 2)
    # whole degrees, written once a minute while it reads the same: a quarter of an hour old is still now
    unit_t = minute_steps(store, mapping.get("outdoor_unit"), t, end, fresh_min=15)
    e_air = np.full(len(t), np.nan)
    if mapping.get("outdoor_humidity") and mapping.get("outdoor"):  # a hygrometer reports on a change only
        e_air = frost.vapour(minute_steps(store, mapping["outdoor"], t, end, fresh_min=60),
                             minute_steps(store, mapping["outdoor_humidity"], t, end, fresh_min=60), np.nan)
    if w:
        e_w = frost.vapour(tout, _weather_at(store, w, t, end, 4), np.nan)
        e_air = np.where(np.isfinite(e_air), e_air, e_w)
    e_air = np.where(np.isfinite(e_air), e_air, frost.vapour(np.where(np.isfinite(tout), tout, 5.0), np.nan))
    return {"t": t, "kw": kw, "known": known, "run": run, "tout": tout, "unit_t": unit_t, "e_air": e_air}


def find(store, mapping: dict, meta: dict, layout, st, start: int, end: int):
    """Defrosts from start to end, in runs and right after a stop, with the minutes they were found in
    (minutes()); None for the events where no phase was recorded. st: the Settings."""
    from .model.defrost import detect, detect_after_stop
    m = minutes(store, mapping, meta, layout, int(start), int(end))
    if not np.isfinite(m["kw"]).any():
        return None, m
    t, kw, run, tout = m["t"], m["kw"], m["run"], m["tout"]
    ev = detect(t, kw, run, tout, m["unit_t"], drop=st.defrost_drop, max_len=int(st.defrost_max_min), min_pre_kw=st.defrost_min_kw,
                min_dip_kw=st.defrost_dip_kw, warm=st.defrost_warm_k)
    ev = sorted(ev + detect_after_stop(t, kw, run, tout, events=ev, min_pre_kw=st.defrost_min_kw), key=lambda e: e["start"])
    return ev, m


def _at(m: dict, ev: list[dict], kind: str | None = None) -> list[int]:
    return [int(k) for k in np.searchsorted(m["t"], [e["start"] for e in ev if kind is None or e["kind"] == kind])]


def fit(store, mapping: dict, meta: dict, layout, st, start: int, end: int) -> dict | None:
    """The frost model fitted on the defrosts found from start to end (model/frost.py); None without a phase."""
    ev, m = find(store, mapping, meta, layout, st, start, end)
    if ev is None:
        return None
    p = frost.fit(m["run"], m["tout"], m["e_air"], _at(m, ev, "run"), _at(m, ev, "stop"), known=m["known"])
    runs = [e["minutes"] for e in ev if e["kind"] == "run"]
    return {**p, "defrost_min": float(np.median(runs)) if p["fitted"] and runs else 8.0, "start": int(start), "end": int(end)}


def replayed(store, mapping: dict, meta: dict, layout, st, p: dict, start: int, end: int):
    """The frost by the minute from start to end as it grew and melted, cleared at each defrost found
    (from 0 at start: start a day or two before what is wanted). Returns (minutes(), frost, events)
    or None without a phase."""
    ev, m = find(store, mapping, meta, layout, st, start, end)
    if ev is None:
        return None
    return m, frost.replay(p, m["run"], m["tout"], m["e_air"], _at(m, ev)), ev
