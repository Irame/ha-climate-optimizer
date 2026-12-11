"""Training in a separate process, so planning and the proxies' questions
are answered while it runs."""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing as mp
import os
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .collector import tracked_entities

log = logging.getLogger(__name__)


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_progress(path: str | None, d: dict) -> None:
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({**d, "t": time.time()}, f)
    os.replace(tmp, path)


POWER_MIN_DAYS = 3  # days under the new power control before training on them alone


def power_window(start: float, switch: float | None, now: float, min_days: float = POWER_MIN_DAYS) -> tuple[float, str | None]:
    """Where training starts. After a unit went over to setpoint power control its
    levels mean something else: once there are a few days of it, only those; until
    then all days, the earlier read with the fan levels then, and a note."""
    if not switch or switch <= start:
        return start, None
    day = time.strftime("%Y-%m-%d", time.localtime(switch / 1000))
    if now - switch >= min_days * 864e5:
        return switch, f"trained on the days since the change of power control ({day})"
    return start, (f"power control changed on {day}: trained on all days for now, "
                   f"on those since once there are {min_days:g}")


def train_job(export: dict, layout: dict, mapping: dict, initial: dict | None, progress_path: str | None = None,
              exclude: list | None = None, opts: dict | None = None) -> dict:
    """opts: check_share (of the days held back to check on), training_effort (model runs at
    most), exclude_after_h (hours left out after each time not to train on)."""
    opts = opts or {}
    from .model.dataset import build_grid, exclude_periods, parse_rows
    from .model.fit import train
    from .model.layout import Layout, Params

    from .planner import regrid_units, unit_offsets

    write_progress(progress_path, {"stage": "grid"})
    lay = Layout.from_dict(layout)
    mapping = {k: v for k, v in mapping.items() if k != "outdoor_fit"}  # learned anew from all the days
    grid = build_grid(parse_rows(export), lay, mapping)
    if exclude:
        exclude_periods(grid, exclude, after_h=float(opts.get("exclude_after_h", 6.0)))
    offs = unit_offsets(mapping)  # under setpoint control the levels are these offsets: heat learned along them
    res = train(lay, grid, regrid_units(Params.from_dict(initial), offs) if initial else None,
                progress=lambda d: write_progress(progress_path, d), val_share=float(opts.get("check_share", 0.25)),
                max_nfev=opts.get("training_effort"))
    report = {**res["report"], **({"outdoor_fit": grid.outdoor_fit} if grid.outdoor_fit else {})}
    return {"params": regrid_units(res["params"], offs).to_dict(), "checked": regrid_units(res["checked"], offs).to_dict(),
            "report": _plain(report)}


class Trainer:
    def __init__(self, planner, progress_path: str | None = None):
        self.planner = planner
        self.running = False
        self.started: float | None = None
        self.error: str | None = None
        self.progress_path = progress_path
        self._pool: ProcessPoolExecutor | None = None

    def progress(self) -> dict | None:
        """Where a running training is: stage, and for the fit how far into its budget."""
        if not self.running:
            return None
        d = {"stage": "export"}
        if self.progress_path:
            try:
                with open(self.progress_path) as f:
                    d = json.load(f)
            except (OSError, ValueError):
                pass
        return {**d, "elapsed_s": time.time() - (self.started or time.time())}

    async def run(self, use_current: bool = True) -> None:
        if self.running:
            return
        self.running, self.started, self.error = True, time.time(), None
        write_progress(self.progress_path, {"stage": "export"})
        p = self.planner
        cfg = p.cfg
        try:
            now = int(time.time() * 1000)
            ents = tracked_entities(cfg.mapping)
            full = now - cfg.history_days * 864e5
            st = cfg.settings_obj()
            start, note = power_window(full, p.power_switch(), now, st.power_min_days)
            opts = {"check_share": st.check_share, "training_effort": int(st.training_effort), "exclude_after_h": st.exclude_after_h}
            if self._pool is None:
                self._pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            # start from the last checked model: the one planning has seen the days now checked
            initial = (p.store.get("params_checked") or p.params.to_dict()) if (use_current and p.params) else None
            loop = asyncio.get_running_loop()
            tz = p.tz()
            excluded = [(datetime.fromisoformat(x.start).replace(tzinfo=tz).timestamp() * 1000,
                         datetime.fromisoformat(x.end).replace(tzinfo=tz).timestamp() * 1000, x.note) for x in cfg.train_exclude]

            async def job(since):
                export = await asyncio.to_thread(p.store.export, ents, int(since), now,
                                                 p.collector.meta, {**p.location(), "tz": str(p.tz())})
                return await loop.run_in_executor(self._pool, train_job, export, cfg.layout, p.mapping(), initial,
                                                  self.progress_path, excluded, opts)

            try:
                res = await job(start)
            except ValueError as e:
                if start <= full:
                    raise
                # the days since the change of control are too few to learn from yet: all of them
                log.info("training on the days since the change of control failed (%s); on all days", e)
                note = f"too little since the change of power control to learn from it alone ({e}); trained on all days"
                res = await job(full)
            from .model.layout import Params
            report = {**res["report"], "finished": time.time() * 1000, **({"power_note": note} if note else {})}
            p.remember_model(res["params"], res["checked"], report)  # before it replaces the model planning with now
            p.params = Params.from_dict(res["params"])
            p.report = report
            p.store.put("params", res["params"])
            p.store.put("params_checked", res["checked"])
            p.store.put("report", p.report)
            p.store.put("model_kept", None)
            if res["report"].get("outdoor_fit"):
                p.store.put("outdoor_fit", res["report"]["outdoor_fit"])
            log.info("trained: rmse %s", res["report"].get("rmse_val"))
        except Exception as e:
            log.exception("training failed")
            self.error = str(e)
        finally:
            self.running = False
        try:  # the frost on the outdoor unit, learned from the defrosts found (training or not)
            await asyncio.to_thread(p.refit_frost)
        except Exception:
            log.exception("fitting the frost model failed")

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
