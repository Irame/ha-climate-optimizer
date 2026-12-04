"""Defrosting the outdoor unit, found in what its phase draws.

In the cold the outdoor unit's coil frosts over; every so often the unit stops heating the rooms
and runs backwards a few minutes to melt it. The rooms' units say nothing of it (their proxies
still say heating), but the phase shows it: from the steady draw of a run to a fraction of it
within a minute or two, a few minutes there, then back. Found here in one-minute means:

- some AC unit running (its proxy says heating) through the ten minutes before and throughout,
- the phase at least `min_pre_kw` before (the median of those ten minutes),
- dropping below `drop` of that, and back above `recover` of it within `max_len` minutes
  (at least two: one low minute is the meter, or a unit changing level).

Right after the units stop, the outdoor unit often melts its coil once more before resting: the
phase falls with the compressor, rises again to a few hundred watts for two or three minutes, and
falls to rest (`detect_after_stop`). A unit still running after its proxy said off draws more than
that, and another load on the phase does not fall back; neither is counted.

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
                    out.append({"kind": "run", "start": int(t[k]), "end": int(t[j]), "minutes": int(j - k), "before_kw": round(pre, 3),
                                "low_kw": round(float(np.nanmin(low)), 3),
                                "ran_min": int(k - since),  # since the run began, or the defrost before ended
                                "tout": None if tout is None or not np.isfinite(tout[k]) else round(float(tout[k]), 1)})
                    since = j
                    k = j + 1
                    continue
        k += 1
    return out


def detect_after_stop(t: np.ndarray, kw: np.ndarray, running: np.ndarray, tout: np.ndarray | None = None, *,
                      events: list[dict] = (), pre_min: int = 10, min_pre_kw: float = 0.8, window: int = 6,
                      rest_from: int = 8, rest_to: int = 16, min_kw: float = 0.2, above_rest: float = 0.15,
                      rise: float = 0.1, max_kw: float = 1.0, max_share: float = 0.6, back: float = 0.05) -> list[dict]:
    """Defrosts in the minutes after every AC unit stopped. A stop counts when the run before it drew at
    least `min_pre_kw` (the median of its last `pre_min` minutes, the one the stop falls in left out).
    What the proxies say after it is not asked: they often say heating a few minutes with nothing
    drawn, and a unit that does start lifts the rest and so is not counted. Within the first `window` minutes the phase must
    rise again by `rise` after falling, stay at least `min_kw` and `above_rest` over the rest (the
    median of minutes `rest_from` to `rest_to`) for two minutes or more, peak below `max_kw` and below
    `max_share` of the run, and be back within `back` of the rest by minute `rest_from`.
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
        if pre < min_pre_kw or not np.isfinite(w).all() or not np.isfinite(rest_w).any():
            continue
        rest = float(np.nanmedian(rest_w))
        high = (w >= min_kw) & (w - rest >= above_rest)
        lows = np.minimum.accumulate(w)
        peak = int(np.argmax(w))
        if (high.sum() < 2 or w[peak] > min(max_kw, max_share * pre) or peak == 0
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
                    "low_kw": round(float(lows[peak - 1]), 3), "peak_kw": round(float(w[peak]), 3),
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
