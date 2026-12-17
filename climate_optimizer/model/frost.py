"""Frost on the outdoor unit's coil: how much has grown, and when the unit will defrost next.

While the unit heats, its coil runs some kelvin colder than the air (`coil_dk`). Below 0 °C the
moisture in the air freezes on it, the faster the more water the air carries over what ice at the
coil's temperature holds (both as vapour pressure, hPa): cold dry air frosts little, air near
0 °C and damp the most. Above `coil_dk` outside the coil stays above freezing and nothing grows.
With the unit off, frost melts once it is above 0 °C outside (`melt` per kelvin-minute). A
defrost clears it, and the unit defrosts once the frost reaches 1.

Fitted on the defrosts found in the phase (model/defrost.py): `rate` (frost per hPa-minute) so
that they came at 1, `coil_dk` (held near 6 K where the defrosts do not tell) and `melt` by trying
a grid of them. A defrost that came long
before or after the frost said is the error; a crossing of 1 in a run with no defrost found
counts against it too. The humidity: of the air outside (a hygrometer, or the weather's);
without any, `rh_default`.

Right after the units stop, the unit often defrosts once more (detect_after_stop); found, that
clears the frost too, but it is not foretold: after some stops it comes, after most not.
"""

from __future__ import annotations

import numpy as np

MIN = 60_000
DEFAULT = {"coil_dk": 5.0, "rate": 0.015, "melt": 0.03, "rh_default": 0.85, "events": 0, "fitted": False}


def esat_water(t):
    """Saturation vapour pressure over water (hPa) at t °C (Magnus)."""
    t = np.asarray(t, float)
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def esat_ice(t):
    """Saturation vapour pressure over ice (hPa) at t °C."""
    t = np.asarray(t, float)
    return 6.112 * np.exp(22.46 * t / (272.62 + t))


def vapour(temp, rh, rh_default: float = DEFAULT["rh_default"]):
    """The air's vapour pressure (hPa) from its temperature (°C) and relative humidity (0..1, or %),
    rh_default where none is known."""
    temp = np.asarray(temp, float)
    rh = np.asarray(rh, float) * np.ones_like(temp)
    rh = np.where(rh > 1.5, rh / 100.0, rh)
    rh = np.where(np.isfinite(rh) & (rh > 0), np.clip(rh, 0.0, 1.0), rh_default)
    return rh * esat_water(temp)


def growth(tout, e_air, coil_dk):
    """Frost per running minute and unit rate: the air's vapour over ice's at the coil, where the
    coil is below 0 °C. Broadcasts (coil_dk a grid against minutes, say)."""
    tc = np.asarray(tout, float) - np.asarray(coil_dk, float)
    g = np.asarray(e_air, float) - esat_ice(np.minimum(tc, 0.0))
    return np.where((tc < 0) & np.isfinite(g), np.maximum(g, 0.0), 0.0)


def run_on(p: dict, F0: float, running, tout, e_air, minutes=1.0, defrost_min: float = 8.0):
    """Frost after each of the steps (minutes long, any length): grown over the share of each step
    the unit runs, melted over the rest. Where it reaches 1 the unit defrosts (defrost_min long,
    nothing grows meanwhile) and it grows again from 0; returns (frost at each step's end,
    [(step, fraction of the step where it reached 1)])."""
    running = np.asarray(running, float)
    tout = np.asarray(tout, float)
    minutes = np.asarray(minutes, float) * np.ones(len(running))
    grow = p["rate"] * growth(tout, e_air, p["coil_dk"]) * running * minutes
    melt = p["melt"] * np.maximum(np.nan_to_num(tout), 0.0) * (1.0 - running) * minutes
    F = float(F0)
    out = np.empty(len(running))
    hits = []
    for k in range(len(running)):
        g, pos, hit = grow[k], 0.0, False
        while g > 0 and pos < 1.0 and F + g * (1.0 - pos) >= 1.0:
            pos += (1.0 - F) / g
            hits.append((k, pos))
            F, hit = 0.0, True
            pos += defrost_min / max(minutes[k], 1e-9)
        if hit:
            F += g * max(0.0, 1.0 - pos)
        else:
            F = max(0.0, F + g - melt[k])
        out[k] = F
    return out, hits


def replay(p: dict, running, tout, e_air, resets, F0: float = 0.0) -> np.ndarray:
    """Frost by the minute as it was: grown and melted as above, cleared at the minutes in resets
    (the defrosts found); not cleared by itself at 1 (the unit decides, not the model)."""
    running = np.asarray(running, bool)
    tout = np.asarray(tout, float)
    grow = p["rate"] * growth(tout, e_air, p["coil_dk"]) * running
    melt = p["melt"] * np.maximum(np.nan_to_num(tout), 0.0) * ~running
    reset = np.zeros(len(running), bool)
    reset[[k for k in resets if 0 <= k < len(running)]] = True
    F = float(F0)
    out = np.empty(len(running))
    for k in range(len(running)):
        if reset[k]:
            F = 0.0
        F = max(0.0, F + grow[k] - melt[k])
        out[k] = F
    return out


def fit(running, tout, e_air, events, stops=(), known=None, min_events: int = 5) -> dict:
    """The parameters that best put the defrosts found at a frost of 1.

    running, tout, e_air: by the minute; events: the minutes the defrosts in runs began; stops: those
    after a stop began (clear the frost, not scored as a defrost, but frost that crossed 1 before them
with no defrost counts against, as in the last stretch); known: minutes where the phase was read by the
    minute (elsewhere a defrost could not have been found, so the frost is not known: started again
    from 0 after, and the first defrost after not scored). DEFAULT with too few defrosts."""
    running = np.asarray(running, bool)
    n = len(running)
    tout = np.nan_to_num(np.asarray(tout, float), nan=5.0)
    e_air = np.asarray(e_air, float)
    known = np.ones(n, bool) if known is None else np.asarray(known, bool)
    is_ev = np.zeros(n, bool)
    is_ev[[k for k in events if 0 <= k < n]] = True
    is_st = np.zeros(n, bool)
    is_st[[k for k in stops if 0 <= k < n]] = True
    if is_ev.sum() < min_events:
        return {**DEFAULT, "events": int(is_ev.sum())}
    dks = np.arange(2.0, 10.1, 1.0)
    melts = np.array([0.0, 0.003, 0.01, 0.03, 0.1])
    rates = np.exp(np.linspace(np.log(1e-3), np.log(0.3), 60))
    DK, ML, RT = (x.ravel() for x in np.meshgrid(dks, melts, rates, indexing="ij"))
    F = np.zeros(len(DK))
    top = np.zeros(len(DK))  # the most it reached since it was last cleared
    loss = np.zeros(len(DK))
    scored = 0
    fresh = True  # the frost is not known yet: from the start, or after the phase was not read by the minute
    run_k = np.flatnonzero(running)
    g_dk = growth(tout[run_k, None], e_air[run_k, None], dks[None, :])  # (running minutes, coil_dk)
    dk_of = np.searchsorted(dks, DK)
    gi = 0
    for k in range(n):
        if not known[k]:
            F[:] = 0.0
            top[:] = 0.0
            fresh = True
            if running[k]:
                gi += 1
            continue
        if is_ev[k]:
            if not fresh:
                loss += np.log(np.maximum(F, 1e-6)) ** 2 + np.log(np.maximum(top, 1.0)) ** 2
                scored += 1
            F[:] = 0.0
            top[:] = 0.0
            fresh = False
        elif is_st[k]:
            if not fresh:
                loss += np.log(np.maximum(top, 1.0)) ** 2  # crossed 1 in the run before, with no defrost in it
            F[:] = 0.0
            top[:] = 0.0
            fresh = False
        if running[k]:
            F += RT * g_dk[gi][dk_of]
            gi += 1
            np.maximum(top, F, out=top)
        elif tout[k] > 0:
            np.maximum(F - ML * tout[k], 0.0, out=F)
    if not fresh:
        loss += np.log(np.maximum(top, 1.0)) ** 2  # the last stretch: crossing 1 with no defrost
    if scored < min_events:
        return {**DEFAULT, "events": int(scored)}
    # how far below the air the coil runs shows only where the unit ran at around that outside: a week
    # without running above 4 °C cannot tell 6 K from 13. Held near the usual 6 K where the defrosts do not say
    j = int(np.argmin(loss + 0.25 * ((DK - 6.0) / 2.0) ** 2))
    return {"coil_dk": float(DK[j]), "rate": float(RT[j]), "melt": float(ML[j]), "rh_default": DEFAULT["rh_default"],
            "events": int(scored), "rms_log": round(float(np.sqrt(loss[j] / scored)), 3), "fitted": True}


def running_minutes_to_defrost(p: dict, tout: float, rh: float = DEFAULT["rh_default"]) -> float | None:
    """How long the unit runs from clear to its next defrost at a steady tout and humidity."""
    g = float(growth(tout, vapour(tout, rh, p.get("rh_default", DEFAULT["rh_default"])), p["coil_dk"]))
    return 1.0 / (p["rate"] * g) if g > 0 else None
