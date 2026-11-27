"""Defrosting the outdoor unit, found in what its phase draws.

In the cold the outdoor unit's coil frosts over; every so often the unit stops heating the rooms
and runs backwards a few minutes to melt it. The rooms' units say nothing of it (their proxies
still say heating), but the phase shows it: from the steady draw of a run to a fraction of it
within a minute or two, a few minutes there, then back. Found here in one-minute means:

- some AC unit running (its proxy says heating) through the ten minutes before and throughout,
- the phase at least `min_pre_kw` before (the median of those ten minutes),
- dropping below `drop` of that, and back above `recover` of it within `max_len` minutes
  (at least two: one low minute is the meter, or a unit changing level).

Found only, not yet planned with: the Model page lists them, to be checked against what the unit
was heard doing, before the plans count on them.
"""

from __future__ import annotations

import numpy as np

MIN = 60_000


def detect(t: np.ndarray, kw: np.ndarray, running: np.ndarray, tout: np.ndarray | None = None, *, pre_min: int = 10,
           max_len: int = 20, drop: float = 0.45, recover: float = 0.75, min_pre_kw: float = 0.8) -> list[dict]:
    """t: minute starts (ms, one a minute); kw: the phase's draw; running: some AC unit heating."""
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
            if np.isfinite(pre) and pre >= min_pre_kw and kw[k] < drop * pre:
                j = k
                while j < n and j - k <= max_len and (not np.isfinite(kw[j]) or kw[j] < recover * pre):
                    j += 1
                if 2 <= j - k <= max_len and j < n and run[k:j + 1].all():
                    low = kw[k:j]
                    out.append({"start": int(t[k]), "end": int(t[j]), "minutes": int(j - k), "before_kw": round(pre, 3),
                                "low_kw": round(float(np.nanmin(low)), 3),
                                "ran_min": int(k - since),  # since the run began, or the defrost before ended
                                "tout": None if tout is None or not np.isfinite(tout[k]) else round(float(tout[k]), 1)})
                    since = j
                    k = j + 1
                    continue
        k += 1
    return out


def summary(events: list[dict], running_min: np.ndarray, tout: np.ndarray | None, width: float = 2.0) -> list[dict]:
    """Per band of outside temperature: how many, per hour of running, how long, after how long a run."""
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
                    "per_running_h": round(len(ev) / x["running_h"], 2) if x["running_h"] >= 1 else None,
                    "minutes": float(np.median([e["minutes"] for e in ev])) if ev else None,
                    "ran_min": float(np.median([e["ran_min"] for e in ev])) if ev else None})
    return out
