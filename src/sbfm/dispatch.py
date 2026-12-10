"""Hourly energy simulation: PV, load, battery dispatch and grid exchange.

The dispatch is a transparent rule-based (greedy) strategy, not an optimiser:

* behind the meter - PV serves load first; surplus charges the battery; the
  battery discharges to load inside the discharge window (the tariff peak by
  default); whatever is left is exported, up to the connection limit.
* PPA - energy above the connection limit always charges the battery. PV below
  the limit is shifted into the premium window only when that pays for the
  round-trip loss (``premium_multiplier * efficiency > 1``).

The loop runs over 8760 hours but is vectorised across "scenarios" (project
years, and Monte Carlo draws), each with its own PV and battery scale.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BEHIND_THE_METER, ProjectInputs
from .profiles import HOURS, hour_mask, load_shape, pv_shape

_FLOWS = ("pv_gen", "to_load_peak", "to_load_offpeak", "grid_premium", "grid_base",
          "charge_in", "discharge_out", "curtailed", "grid_import")


@dataclass
class EnergyResult:
    """Annual energy flows in kWh. Arrays have shape (years,) or (draws, years)."""
    pv_gen: np.ndarray
    to_load_peak: np.ndarray       # load served by PV or battery in tariff-peak hours
    to_load_offpeak: np.ndarray
    grid_premium: np.ndarray       # energy delivered to the grid in premium hours
    grid_base: np.ndarray          # energy delivered to the grid in all other hours
    charge_in: np.ndarray          # PV energy sent into the battery
    discharge_out: np.ndarray      # energy leaving the battery (after losses)
    curtailed: np.ndarray
    grid_import: np.ndarray        # residual load bought from the grid
    annual_load: float

    @property
    def to_load(self) -> np.ndarray:
        return self.to_load_peak + self.to_load_offpeak

    @property
    def to_grid(self) -> np.ndarray:
        return self.grid_premium + self.grid_base

    @property
    def delivered(self) -> np.ndarray:
        """Useful energy: served to load plus delivered to the grid."""
        return self.to_load + self.to_grid

    def draw(self, i: int) -> "EnergyResult":
        return EnergyResult(*(getattr(self, k)[i] for k in _FLOWS), self.annual_load)


# ---------------------------------------------------------------------- #
def _setup(inp: ProjectInputs) -> dict:
    pv, bess, t = inp.pv, inp.bess, inp.tariff
    btm = t.mode == BEHIND_THE_METER
    pv_kw = pv.capacity_kwp * pv.specific_yield * pv_shape(
        pv.latitude, pv.mounting, pv.tilt, pv.cloudy_months, inp.seed,
        pv.profile_csv, inp.base_dir)

    if btm:
        ld = inp.load
        load_kw = ld.annual_kwh * load_shape(ld.profile, ld.weekend_days, ld.weekend_factor,
                                             inp.seed, ld.profile_csv, inp.base_dir)
        price_mask = hour_mask(t.peak_hours)                  # peak-tariff hours
        discharge_ok = hour_mask(bess.discharge_hours or t.peak_hours)
        best_price = t.import_peak if (discharge_ok & price_mask).any() else t.import_offpeak
        worth_it = t.export_rate < bess.round_trip_efficiency * best_price
    else:
        load_kw = np.zeros(HOURS)
        window = t.premium_hours or [18, 23]
        price_mask = hour_mask(window) if t.premium_hours else np.zeros(HOURS, dtype=bool)
        discharge_ok = hour_mask(bess.discharge_hours or window)
        worth_it = t.premium_multiplier * bess.round_trip_efficiency > 1.0

    charge_from_pv = hour_mask(bess.charge_hours) & ~discharge_ok & bool(worth_it)
    return dict(pv_kw=pv_kw, load_kw=load_kw, price_mask=price_mask,
                charge_from_pv=charge_from_pv, discharge_ok=discharge_ok,
                to_grid=not btm, limit=t.export_limit_kw)


def _dispatch(setup: dict, inp: ProjectInputs, pv_scale: np.ndarray, cap_scale: np.ndarray,
              record: bool = False):
    """Run 8760 hours for every scenario in ``pv_scale`` / ``cap_scale`` (1-D, same size)."""
    bess = inp.bess
    n = pv_scale.size
    pv_kw, load_kw = setup["pv_kw"], setup["load_kw"]
    price_mask, to_grid = setup["price_mask"], setup["to_grid"]
    charge_from_pv, discharge_ok = setup["charge_from_pv"], setup["discharge_ok"]
    limit = np.inf if setup["limit"] is None else float(setup["limit"])

    has_bess = bess.enabled
    eta = np.sqrt(bess.round_trip_efficiency)      # split evenly between charge and discharge
    power = bess.power_kw
    e_max = bess.energy_kwh * cap_scale
    e_min = bess.min_soc * e_max
    soc = e_min.copy()

    acc = {k: np.zeros(n) for k in _FLOWS}
    zeros = np.zeros(n)
    log = {k: np.zeros(HOURS) for k in
           ("pv", "load", "charge", "discharge", "export", "curtailed", "soc")} if record else None

    for h in range(HOURS):
        gen = pv_kw[h] * pv_scale
        load = load_kw[h]
        if pv_kw[h] == 0.0 and not (has_bess and discharge_ok[h]):
            if load:                               # night, battery idle: all load from grid
                acc["grid_import"] += load
            if record:
                log["load"][h], log["soc"][h] = load, soc[0]
            continue

        direct = np.minimum(gen, load)
        surplus = gen - direct
        deficit = load - direct
        charge = discharge = zeros

        if has_bess:
            available = surplus if charge_from_pv[h] else np.maximum(surplus - limit, 0.0)
            charge = np.minimum(np.minimum(available, power), (e_max - soc) / eta)
            charge = np.maximum(charge, 0.0)
            soc = soc + charge * eta
            surplus = surplus - charge
            if discharge_ok[h]:
                need = np.clip(limit - surplus, 0.0, power) if to_grid else deficit
                discharge = np.minimum(np.minimum(need, power),
                                       np.maximum(soc - e_min, 0.0) * eta)
                discharge = np.where(charge > 0, 0.0, discharge)
                soc = soc - discharge / eta

        export = np.minimum(surplus, limit)
        curtailed = surplus - export
        if to_grid:
            grid_out, served = export + discharge, direct
        else:
            grid_out, served = export, direct + discharge

        acc["pv_gen"] += gen
        acc["charge_in"] += charge
        acc["discharge_out"] += discharge
        acc["curtailed"] += curtailed
        acc["grid_import"] += load - served
        if price_mask[h]:
            acc["to_load_peak"] += served
            acc["grid_premium"] += grid_out
        else:
            acc["to_load_offpeak"] += served
            acc["grid_base"] += grid_out

        if record:
            log["pv"][h], log["load"][h] = gen[0], load
            log["charge"][h], log["discharge"][h] = charge[0], discharge[0]
            log["export"][h], log["curtailed"][h], log["soc"][h] = export[0], curtailed[0], soc[0]

    return acc, log


def _scales(inp: ProjectInputs, yield_mult: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PV and battery-capacity scale for each (draw, year)."""
    years = np.arange(1, inp.finance.project_life + 1)
    pv_scale = np.outer(yield_mult, (1 - inp.pv.degradation) ** (years - 1))
    r = inp.bess.replacement_year
    age = np.where(years > r, years - r - 1, years - 1) if r else years - 1
    cap_scale = np.tile((1 - inp.bess.capacity_fade) ** age, (yield_mult.size, 1))
    return pv_scale, cap_scale


def _physical_key(inp: ProjectInputs, yield_mult: float) -> str:
    """Everything the energy simulation depends on (prices only enter via one rule)."""
    d = inp.to_dict()
    for k in ("capex_per_kwp", "opex_per_kwp_yr"):
        d["pv"].pop(k)
    for k in ("capex_per_kwh", "capex_per_kw", "opex_pct_capex", "replacement_cost_fraction"):
        d["bess"].pop(k)
    t = d.pop("tariff")
    d.pop("name")
    fin = d.pop("finance")
    setup = _setup(inp)
    d["x"] = [t["mode"], t["peak_hours"], t["premium_hours"], t["export_limit_kw"],
              bool(setup["charge_from_pv"].any()), fin["project_life"], round(yield_mult, 9)]
    return json.dumps(d, sort_keys=True, default=str)


_CACHE: dict[str, EnergyResult] = {}


def simulate_lifetime(inp: ProjectInputs, yield_mult: float = 1.0) -> EnergyResult:
    """Annual energy flows for every project year (cached on the physical inputs)."""
    key = _physical_key(inp, yield_mult)
    if key not in _CACHE:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = simulate_lifetime_batch(inp, np.array([yield_mult])).draw(0)
    return _CACHE[key]


def simulate_lifetime_batch(inp: ProjectInputs, yield_mults: np.ndarray) -> EnergyResult:
    """Annual energy flows with shape (draws, years) for a vector of yield multipliers."""
    yield_mults = np.atleast_1d(np.asarray(yield_mults, dtype=float))
    pv_scale, cap_scale = _scales(inp, yield_mults)
    acc, _ = _dispatch(_setup(inp), inp, pv_scale.ravel(), cap_scale.ravel())
    shape = pv_scale.shape
    annual_load = inp.load.annual_kwh if inp.load else 0.0
    return EnergyResult(*(acc[k].reshape(shape) for k in _FLOWS), annual_load)


def simulate_hourly(inp: ProjectInputs) -> pd.DataFrame:
    """Hour-by-hour flows (kW) and state of charge (kWh) for year 1."""
    acc, log = _dispatch(_setup(inp), inp, np.ones(1), np.ones(1), record=True)
    df = pd.DataFrame(log)
    df.index.name = "hour"
    df["grid_import"] = np.maximum(df["load"] - (df["pv"] - df["charge"] - df["export"]
                                                 - df["curtailed"]) - df["discharge"], 0.0) \
        if inp.tariff.mode == BEHIND_THE_METER else 0.0
    return df
