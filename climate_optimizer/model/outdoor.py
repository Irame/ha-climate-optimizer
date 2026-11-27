"""The outside temperature from two thermometers: one where the sun gets at it (a balcony), and
the outdoor unit's own, which reports only while the unit runs and says nothing in between.

While the unit has run a few minutes, its reading is the outside temperature, less what its own
air adds (the coil, the compressor beside it): that offset is what it reads above the balcony's
thermometer in the dark. Otherwise the balcony's reading, less what the sun adds to it: how much
it reads above the unit's (offset taken off) per kW/m² of sun on each facade, learned where both
read in daylight. Without enough of both yet, the balcony's reading as it is.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

MIN_POINTS = 24  # two hours of five-minute steps, of each (dark, lit)
DARK = 0.005  # kW/m² of sun on all facades together below which it is dark


def fresh_steps(running: np.ndarray) -> np.ndarray:
    """Steps the outdoor unit has run through, and the one before: its thermometer reads now."""
    r = np.asarray(running, float) > 0.5
    out = r.copy()
    out[1:] &= r[:-1]
    out[0] = False
    return out


def fit(balcony: np.ndarray, unit: np.ndarray, fresh: np.ndarray, sol: np.ndarray) -> dict | None:
    """{"offset": K the unit's reads above the balcony's in the dark, "sun": K per kW/m² on the
    facades (D, E, S, W) the balcony's reads high, "dark", "lit": steps learned from}, or None."""
    sol = np.asarray(sol, float)
    ok = fresh & np.isfinite(balcony) & np.isfinite(unit)
    lit_all = sol.sum(axis=1) >= DARK
    dark = ok & ~lit_all
    if dark.sum() < MIN_POINTS:
        return None
    off = float(np.median(unit[dark] - balcony[dark]))
    lit = ok & lit_all
    coef = np.zeros(sol.shape[1])
    if lit.sum() >= MIN_POINTS:
        y = balcony[lit] - (unit[lit] - off)  # what the sun adds to the balcony's
        coef, _ = nnls(sol[lit], np.clip(y, -5.0, 25.0))
    return {"offset": round(off, 3), "sun": [round(float(c), 3) for c in coef], "dark": int(dark.sum()), "lit": int(lit.sum())}


def blend(balcony: np.ndarray, unit: np.ndarray | None, fresh: np.ndarray, sol: np.ndarray, f: dict | None) -> np.ndarray:
    """The outside temperature per step, as the module says."""
    if not f:
        return balcony
    corrected = balcony - np.asarray(sol, float) @ np.asarray(f["sun"], float)
    if unit is None:
        return corrected
    out = np.where(fresh & np.isfinite(unit), unit - f["offset"], corrected)
    return np.where(np.isfinite(out), out, balcony)
