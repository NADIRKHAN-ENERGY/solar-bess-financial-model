"""Project finance: cash flows, NPV, IRR, LCOE, payback and DSCR.

All cash flows are nominal and annual. Year 0 is financial close / construction;
years 1..N are operating years with cash flows at year end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BEHIND_THE_METER, ProjectInputs
from .dispatch import EnergyResult


# ---------------------------------------------------------------------- #
# Primitives
# ---------------------------------------------------------------------- #
def npv(rate: float, cashflows) -> float:
    """Net present value; ``cashflows[0]`` is at t = 0 and is not discounted."""
    cf = np.asarray(cashflows, dtype=float)
    return float(np.sum(cf / (1.0 + rate) ** np.arange(cf.size)))


_IRR_GRID = np.concatenate([np.linspace(-0.95, 1.0, 391), np.linspace(1.05, 10.0, 180)])


def irr(cashflows) -> float:
    """Internal rate of return: the lowest rate in (-95 %, 1000 %) where NPV crosses zero.

    Returns ``nan`` when there is no sign change (e.g. the project never pays back).
    """
    cf = np.asarray(cashflows, dtype=float)
    t = np.arange(cf.size)
    values = (cf[None, :] / (1.0 + _IRR_GRID[:, None]) ** t[None, :]).sum(axis=1)
    sign = np.sign(values)
    crossings = np.nonzero(sign[:-1] * sign[1:] < 0)[0]
    if crossings.size == 0:
        exact = np.nonzero(sign == 0)[0]
        return float(_IRR_GRID[exact[0]]) if exact.size else float("nan")
    lo, hi = _IRR_GRID[crossings[0]], _IRR_GRID[crossings[0] + 1]
    f_lo = values[crossings[0]]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = float(np.sum(cf / (1.0 + mid) ** t))
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return float(0.5 * (lo + hi))


def annuity_schedule(principal: float, rate: float, tenor: int) -> tuple[np.ndarray, np.ndarray]:
    """Level-payment loan. Returns (interest, principal repaid) for years 1..tenor."""
    if principal <= 0 or tenor <= 0:
        return np.zeros(max(tenor, 0)), np.zeros(max(tenor, 0))
    payment = principal / tenor if rate == 0 else principal * rate / (1 - (1 + rate) ** -tenor)
    interest, repaid = np.zeros(tenor), np.zeros(tenor)
    balance = principal
    for i in range(tenor):
        interest[i] = balance * rate
        repaid[i] = payment - interest[i]
        balance -= repaid[i]
    return interest, repaid


def tax_with_loss_carry_forward(taxable_income: np.ndarray, rate: float) -> np.ndarray:
    """Tax payable when losses are carried forward indefinitely against later profits."""
    tax = np.zeros_like(taxable_income, dtype=float)
    losses = 0.0
    for i, income in enumerate(taxable_income):
        if income < 0:
            losses -= income
        else:
            used = min(losses, income)
            losses -= used
            tax[i] = (income - used) * rate
    return tax


def payback_year(cashflows, rate: float = 0.0) -> float:
    """Year (interpolated) at which cumulative, optionally discounted, cash turns positive."""
    cf = np.asarray(cashflows, dtype=float) / (1.0 + rate) ** np.arange(len(cashflows))
    cum = np.cumsum(cf)
    idx = np.nonzero(cum >= 0)[0]
    if idx.size == 0 or idx[0] == 0:
        return float("nan")
    i = idx[0]
    return float(i - 1 + (-cum[i - 1]) / cf[i])


# ---------------------------------------------------------------------- #
# Cash-flow waterfall
# ---------------------------------------------------------------------- #
def build_cashflows(inp: ProjectInputs, energy: EnergyResult) -> pd.DataFrame:
    """Annual cash-flow waterfall, indexed by year 0..N."""
    pv, bess, t, f = inp.pv, inp.bess, inp.tariff, inp.finance
    n = f.project_life
    yrs = np.arange(1, n + 1)
    esc = (1 + t.escalation) ** (yrs - 1)

    if t.mode == BEHIND_THE_METER:
        rev_main = (energy.to_load_peak * t.import_peak
                    + energy.to_load_offpeak * t.import_offpeak) * esc
        rev_export = energy.to_grid * t.export_rate * (1 + t.export_escalation) ** (yrs - 1)
    else:
        rev_main = (energy.grid_base + energy.grid_premium * t.premium_multiplier) \
            * t.ppa_price * esc
        rev_export = np.zeros(n)
    revenue = rev_main + rev_export

    opex = (pv.capacity_kwp * pv.opex_per_kwp_yr + bess.capex * bess.opex_pct_capex) \
        * (1 + f.opex_escalation) ** (yrs - 1)
    ebitda = revenue - opex

    capex0 = inp.capex
    replacement = np.zeros(n)
    if bess.enabled and bess.replacement_year:
        replacement[bess.replacement_year - 1] = bess.capex * bess.replacement_cost_fraction

    depreciation = np.zeros(n)
    depreciation[: min(f.depreciation_years, n)] += capex0 / f.depreciation_years
    for i in np.nonzero(replacement)[0]:                 # depreciate from the following year
        depreciation[i + 1: i + 1 + f.depreciation_years] += replacement[i] / f.depreciation_years

    debt = capex0 * f.debt_fraction
    interest, principal = np.zeros(n), np.zeros(n)
    if debt > 0:
        interest[: f.debt_tenor], principal[: f.debt_tenor] = annuity_schedule(
            debt, f.interest_rate, f.debt_tenor)
    debt_service = interest + principal

    tax_unlevered = tax_with_loss_carry_forward(ebitda - depreciation, f.tax_rate)
    tax_levered = tax_with_loss_carry_forward(ebitda - depreciation - interest, f.tax_rate)

    project_fcf = ebitda - tax_unlevered - replacement
    cfads = ebitda - tax_levered - replacement           # cash flow available for debt service
    equity_cf = cfads - debt_service

    def col(first, rest):
        return np.concatenate([[first], rest])

    df = pd.DataFrame({
        "energy_delivered_kwh": col(0.0, energy.delivered),
        "revenue_tariff": col(0.0, rev_main),
        "revenue_export": col(0.0, rev_export),
        "revenue": col(0.0, revenue),
        "opex": col(0.0, opex),
        "ebitda": col(0.0, ebitda),
        "capex": col(capex0, replacement),
        "depreciation": col(0.0, depreciation),
        "interest": col(0.0, interest),
        "principal": col(0.0, principal),
        "tax_unlevered": col(0.0, tax_unlevered),
        "tax_levered": col(0.0, tax_levered),
        "cfads": col(0.0, cfads),
        "project_fcf": col(-capex0, project_fcf),
        "equity_cf": col(-(capex0 - debt), equity_cf),
    })
    df.index.name = "year"
    with np.errstate(divide="ignore", invalid="ignore"):
        df["dscr"] = np.where(col(0.0, debt_service) > 0,
                              df["cfads"] / col(1.0, debt_service), np.nan)
    return df


def compute_metrics(inp: ProjectInputs, energy: EnergyResult, cf: pd.DataFrame) -> dict:
    """Headline financial and energy metrics for one run."""
    f = inp.finance
    project = cf["project_fcf"].to_numpy()
    equity = cf["equity_cf"].to_numpy()
    disc = (1 + f.discount_rate) ** cf.index.to_numpy()
    lifetime_cost = (cf["capex"] + cf["opex"]).to_numpy()          # pre-tax
    energy_pv = float((cf["energy_delivered_kwh"].to_numpy() / disc).sum())
    dscr = cf["dscr"].dropna()

    y1 = {k: float(np.atleast_1d(getattr(energy, k))[0]) for k in
          ("pv_gen", "to_load", "to_grid", "curtailed", "discharge_out", "grid_import")}
    usable = inp.bess.energy_kwh * (1 - inp.bess.min_soc)
    m = {
        "capex": inp.capex,
        "project_npv": npv(f.discount_rate, project),
        "project_irr": irr(project),
        "equity_npv": npv(f.cost_of_equity, equity),
        "equity_irr": irr(equity),
        "lcoe": float((lifetime_cost / disc).sum() / energy_pv) if energy_pv > 0 else float("nan"),
        "payback_years": payback_year(project),
        "discounted_payback_years": payback_year(project, f.discount_rate),
        "min_dscr": float(dscr.min()) if len(dscr) else float("nan"),
        "avg_dscr": float(dscr.mean()) if len(dscr) else float("nan"),
        "year1_generation_kwh": y1["pv_gen"],
        "year1_delivered_kwh": y1["to_load"] + y1["to_grid"],
        "year1_export_share": y1["to_grid"] / y1["pv_gen"],
        "year1_curtailed_share": y1["curtailed"] / y1["pv_gen"],
        "year1_bess_cycles": y1["discharge_out"] / usable if usable > 0 else 0.0,
    }
    if inp.tariff.mode == BEHIND_THE_METER:
        m["year1_self_sufficiency"] = y1["to_load"] / energy.annual_load
    return m
