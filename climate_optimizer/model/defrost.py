"""Defrosting the outdoor unit, found in what its phase draws.

In the cold the outdoor unit's coil frosts over; every so often the unit stops heating the rooms
and runs backwards a few minutes to melt it. The rooms' units say nothing of it (their proxies
still say heating), but the phase shows it: from the steady draw of a run to a fraction of it
within a minute or two, a few minutes there, then back. Found here in one-minute means:

- some AC unit running (its proxy says heating) through the ten minutes before and throughout,
- the phase at least `min_pre_kw` before (the median of those ten minutes),
- dropping below `drop` of that, and back above `recover` of it within `max_len` minutes
  (at least two: one low minute is the meter, or a unit changing level).

With another load on the phase (a car charging, the oven) the phase does not fall to a fraction:
it falls by the unit's part. A fall by `min_dip_kw` or more from a steady draw (none of the ten
minutes before under `steady` of their median: not a start-up still climbing, nor a unit already
easing off; and from the minute it falls, not from inside a fall turned away) that comes back (to within a quarter of how deep it went, roughly) counts too, but only
where the outdoor unit's own thermometer warmed by `warm` meanwhile: melting the coil warms the air
at it, a unit easing off does not. Where that thermometer is live and stays put, a fall to a
fraction is not counted either (a unit easing off far). Without one, or one that has not changed in
the hour, the fraction alone decides as before.

Right after the units stop, the outdoor unit often melts its coil once more before resting: the
phase falls with the compressor, rises again to a few hundred watts for two or three minutes, and
falls to rest (`detect_after_stop`), all reckoned over the rest, so another load that stays on
through it does not hide it. A unit still running after its proxy said off draws more than that,
and a load that comes on as the units stop does not fall back; neither is counted.
"""

from __future__ import annotations

import numpy as np

MIN = 60_000


def warmed(unit_t, k: int, j: int, pre_min: int = 10, warm: float = 0.3, look: int = 60) -> bool | None:
    """Did the outdoor unit's thermometer warm by `warm` from the minutes before k to the dip k..j?
    None where it cannot say: none, nothing read, or the same reading for the hour around it
    (stuck, or one that reads whole degrees and had no reason to change)."""
    if unit_t is None:
        return None
    u = np.asarray(unit_t, float)
    before, during = u[max(0, k - pre_min):k], u[k:j + 1]
    wide = u[max(0, k - look):j + 10]
    wide = wide[np.isfinite(wide)]
    if not np.isfinite(before).any() or not np.isfinite(during).any() or len(wide) < 2 or np.ptp(wide) == 0:
        return None
    return bool(np.nanmax(during) - np.nanmedian(before) >= warm)


def detect(t: np.ndarray, kw: np.ndarray, running: np.ndarray, tout: np.ndarray | None = None, unit_t: np.ndarray | None = None, *,
           pre_min: int = 10, max_len: int = 20, drop: float = 0.45, recover: float = 0.75, min_pre_kw: float = 0.8,
           min_dip_kw: float = 0.6, warm: float = 0.3, steady: float = 0.7) -> list[dict]:
    """t: minute starts (ms, one a minute); kw: the phase's draw; running: some AC unit heating;
    unit_t: the outdoor unit's thermometer (°C), where there is one."""
    kw = np.asarray(kw, float)
    run = np.asarray(running, bool)
    n = len(kw)
    out = []
    since = None  # the minute the units started running (or the last defrost ended)
    k = 0
    while k < n:
        if not run[k]:
            since = None
            k += 1
            continue
        if since is None:
            since = k
        if k >= pre_min and run[k - pre_min:k + 1].all() and np.isfinite(kw[k]):
            before = kw[k - pre_min:k]
            pre = float(np.nanmedian(before)) if np.isfinite(before).any() else np.nan
            share = np.isfinite(pre) and pre >= min_pre_kw and kw[k] < drop * pre
            part = np.isfinite(pre) and pre >= min_pre_kw and not share and pre - kw[k] >= min_dip_kw \
                and np.nanmin(before) >= steady * pre and not pre - kw[k - 1] >= min_dip_kw  # from where it falls, not from inside
            if share or part:
                j, low = k, kw[k]
                while j < n and j - k <= max_len:
                    if np.isfinite(kw[j]):
                        low = min(low, kw[j])
                        if share and kw[j] >= recover * pre or part and pre - kw[j] <= 1.4 * (1 - recover) * (pre - low):
                            break
                    j += 1
                ok = 2 <= j - k <= max_len and j < n and run[k:j + 1].all()
                if ok and part and np.nanmin(kw[k:j]) < drop * pre:
                    ok = False  # falling on to a fraction: found from the minute it gets there, as without another load
                w = warmed(unit_t, k, j, pre_min, warm) if ok else None
                if ok and (w is not False if share else w is True):
                    low_kw = float(np.nanmin(kw[k:j]))
                    out.append({"kind": "run", "start": int(t[k]), "end": int(t[j]), "minutes": int(j - k), "before_kw": round(pre, 3),
                                "low_kw": round(low_kw, 3), "loaded": bool(part), "warmed": w,
                                "ran_min": int(k - since),  # since the run began, or the defrost before ended
                                "tout": None if tout is None or not np.isfinite(tout[k]) else round(float(tout[k]), 1)})
                    since = j
                    k = j + 1
                    continue
        k += 1
    return out


def detect_after_stop(t: np.ndarray, kw: np.ndarray, running: np.ndarray, tout: np.ndarray | None = None, *,
                      events: list[dict] = (), pre_min: int = 10, min_pre_kw: float = 0.8, window: int = 6,
                      rest_from: int = 8, rest_to: int = 16, above_rest: float = 0.1, min_peak: float = 0.25,
                      rise: float = 0.1, max_kw: float = 1.0, max_share: float = 0.6, back: float = 0.05) -> list[dict]:
    """Defrosts in the minutes after every AC unit stopped. A stop counts when the run before it drew at
    least `min_pre_kw` over the rest after it (the median of its last `pre_min` minutes, the one the
    stop falls in left out; the rest: the median of minutes `rest_from` to `rest_to`). What the proxies
    say after it is not asked: they often say heating a few minutes with nothing drawn, and a unit that
    does start lifts the rest and so is not counted. Within the first `window` minutes the phase must
    rise again by `rise` after falling, stay `above_rest` over the rest for two minutes or more, peak
    at least `min_peak` over it but less than `max_kw` and `max_share` of the run, and be back within
    `back` of the rest by minute `rest_from`.
    events: the defrosts found in the runs (detect), for how long the unit had run since the last."""
    kw = np.asarray(kw, float)
    run = np.asarray(running, bool)
    n = len(kw)
    ends = sorted(e["end"] for e in events)
    out = []
    for k in np.nonzero(run[:-1] & ~run[1:])[0] + 1:
        k = int(k)
        if k - pre_min - 1 < 0 or k + rest_to > n:
            continue
        before = kw[k - pre_min - 1:k - 1]  # the minute the stop falls in is half a run
        if not np.isfinite(before).any() or not run[k - pre_min - 1:k].all():
            continue
        pre = float(np.nanmedian(before))
        w = kw[k:k + window]
        rest_w = kw[k + rest_from:k + rest_to]
        if not np.isfinite(w).all() or not np.isfinite(rest_w).any():
            continue
        rest = float(np.nanmedian(rest_w))
        if pre - rest < min_pre_kw:
            continue
        high = w - rest >= above_rest
        lows = np.minimum.accumulate(w)
        peak = int(np.argmax(w))
        over = w[peak] - rest
        if (high.sum() < 2 or peak == 0 or over < min_peak or over > min(max_kw, max_share * (pre - rest))
                or w[peak] - lows[peak - 1] < rise):
            continue
        after = kw[k + peak + 1:k + rest_from + 1]
        settled = np.nonzero(np.isfinite(after) & (after <= rest + back))[0]
        if not len(settled):
            continue
        j = k + peak + 1 + int(settled[0])
        r0 = k - 1  # where the run began
        while r0 > 0 and run[r0 - 1]:
            r0 -= 1
        last = max([e for e in ends if e <= t[k]] + [t[r0]])
        out.append({"kind": "stop", "start": int(t[k]), "end": int(t[j]), "minutes": int(j - k), "before_kw": round(pre, 3),
                    "low_kw": round(float(lows[peak - 1]), 3), "peak_kw": round(float(w[peak]), 3), "rest_kw": round(rest, 3),
                    "ran_min": int(round((t[k] - last) / MIN)),  # since the run began, or a defrost in it ended
                    "tout": None if tout is None or not np.isfinite(tout[k]) else round(float(tout[k]), 1)})
    return out


def summary(events: list[dict], running_min: np.ndarray, tout: np.ndarray | None, width: float = 2.0) -> list[dict]:
    """Per band of outside temperature: how many (and how many right after a stop), per hour of running,
    how long, after how long a run."""
    run = np.asarray(running_min, bool)
    bands: dict[float, dict] = {}
    if tout is not None:
        for b, hours in zip(*np.unique(np.floor(np.asarray(tout)[run & np.isfinite(tout)] / width) * width, return_counts=True)):
            bands.setdefault(float(b), {"from": float(b), "to": float(b) + width, "running_h": 0.0, "events": []})["running_h"] = hours / 60
    for e in events:
        if e["tout"] is None:
            continue
        b = float(np.floor(e["tout"] / width) * width)
        bands.setdefault(b, {"from": b, "to": b + width, "running_h": 0.0, "events": []})["events"].append(e)
    out = []
    for b in sorted(bands):
        x = bands[b]
        ev = x.pop("events")
        out.append({**x, "running_h": round(x["running_h"], 1), "count": len(ev),
                    "after_stop": sum(e.get("kind") == "stop" for e in ev),
                    "per_running_h": round(len(ev) / x["running_h"], 2) if x["running_h"] >= 1 else None,
                    # how long the rooms go without heat: the defrosts in a run (after a stop, nobody waits)
                    "minutes": float(np.median(m)) if (m := [e["minutes"] for e in ev if e.get("kind", "run") == "run"]) else None,
                    "ran_min": float(np.median([e["ran_min"] for e in ev])) if ev else None})
    return out
