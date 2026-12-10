"""Scenario analysis: sensitivity (tornado), sweeps, breakeven and Monte Carlo."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BEHIND_THE_METER, ProjectInputs, get_param, with_params
from .dispatch import EnergyResult, simulate_lifetime, simulate_lifetime_batch
from .finance import build_cashflows, compute_metrics


@dataclass
class RunResult:
    inputs: ProjectInputs
    energy: EnergyResult
    cashflows: pd.DataFrame
    metrics: dict


def evaluate(inp: ProjectInputs, yield_mult: float = 1.0) -> RunResult:
    """Run the energy simulation and the financial model once."""
    energy = simulate_lifetime(inp, yield_mult)
    cf = build_cashflows(inp, energy)
    return RunResult(inp, energy, cf, compute_metrics(inp, energy, cf))


# ---------------------------------------------------------------------- #
# One-at-a-time sensitivity
# ---------------------------------------------------------------------- #
@dataclass
class Sensitivity:
    label: str
    paths: list[str]
    delta: float
    kind: str = "relative"      # "relative": x * (1 +/- delta); "absolute": x +/- delta

    def apply(self, inp: ProjectInputs, sign: int) -> ProjectInputs:
        changes = {}
        for p in self.paths:
            base = get_param(inp, p)
            changes[p] = base * (1 + sign * self.delta) if self.kind == "relative" \
                else base + sign * self.delta
        return with_params(inp, changes)

    def describe(self) -> str:
        return f"±{self.delta:.0%}" if self.kind == "relative" else f"±{self.delta * 100:g} pp"


def default_sensitivities(inp: ProjectInputs, metric: str = "project_npv") -> list[Sensitivity]:
    """Standard input ranges. Financing inputs are matched to the metric: project
    metrics are unlevered (WACC matters, the loan does not); equity metrics are the reverse."""
    s = [
        Sensitivity("PV yield", ["pv.specific_yield"], 0.10),
        Sensitivity("PV capex", ["pv.capex_per_kwp"], 0.20),
        Sensitivity("O&M cost", ["pv.opex_per_kwp_yr", "bess.opex_pct_capex"], 0.20),
        Sensitivity("Tariff escalation", ["tariff.escalation"], 0.02, "absolute"),
    ]
    if metric.startswith("equity"):
        s.append(Sensitivity("Interest rate", ["finance.interest_rate"], 0.02, "absolute"))
        if metric == "equity_npv":
            s.append(Sensitivity("Cost of equity", ["finance.cost_of_equity"], 0.02, "absolute"))
    elif metric in ("project_npv", "lcoe"):
        s.append(Sensitivity("Discount rate", ["finance.discount_rate"], 0.02, "absolute"))
    if inp.bess.enabled:
        s.append(Sensitivity("BESS capex", ["bess.capex_per_kwh", "bess.capex_per_kw"], 0.20))
    if inp.tariff.mode == BEHIND_THE_METER:
        s.append(Sensitivity("Grid tariff", ["tariff.import_peak", "tariff.import_offpeak"], 0.20))
        s.append(Sensitivity("Export rate", ["tariff.export_rate"], 0.20))
    else:
        s.append(Sensitivity("PPA price", ["tariff.ppa_price"], 0.20))
    return s


def tornado(inp: ProjectInputs, metric: str = "project_npv",
            sensitivities: list[Sensitivity] | None = None) -> pd.DataFrame:
    """Metric at the low and high value of each input, sorted by swing."""
    base = evaluate(inp).metrics[metric]
    rows = []
    for s in sensitivities or default_sensitivities(inp, metric):
        low = evaluate(s.apply(inp, -1)).metrics[metric]
        high = evaluate(s.apply(inp, +1)).metrics[metric]
        rows.append({"input": s.label, "range": s.describe(), "low_input": low,
                     "high_input": high, "swing": abs(high - low)})
    df = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
    df.attrs["base"] = base
    df.attrs["metric"] = metric
    return df


# ---------------------------------------------------------------------- #
# Sweeps and breakeven
# ---------------------------------------------------------------------- #
def sweep(inp: ProjectInputs, path: str, values) -> pd.DataFrame:
    """Headline metrics for each value of one parameter."""
    rows = [{path: v, **evaluate(with_params(inp, {path: v})).metrics} for v in values]
    return pd.DataFrame(rows)


def bess_sizing(inp: ProjectInputs, energies_kwh, duration_h: float | None = None) -> pd.DataFrame:
    """Economics across battery sizes at fixed duration, relative to PV alone."""
    if duration_h is None:
        duration_h = inp.bess.energy_kwh / inp.bess.power_kw if inp.bess.enabled else 2.0
    pv_only = evaluate(with_params(inp, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0})).metrics
    rows = []
    for e in energies_kwh:
        m = evaluate(with_params(inp, {"bess.energy_kwh": float(e),
                                       "bess.power_kw": float(e) / duration_h})).metrics
        rows.append({"bess_kwh": float(e), "bess_kw": float(e) / duration_h,
                     "project_npv": m["project_npv"], "equity_irr": m["equity_irr"],
                     "npv_vs_pv_only": m["project_npv"] - pv_only["project_npv"],
                     "cycles_per_year": m["year1_bess_cycles"]})
    return pd.DataFrame(rows)


def solve(func, lo: float, hi: float, tol: float = 1e-6) -> float:
    """Root of a monotonic ``func`` on [lo, hi] by bisection. NaN counts as negative."""
    def f(x: float) -> float:
        v = func(x)
        return -np.inf if np.isnan(v) else v

    f_lo, f_hi = f(lo), f(hi)
    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi
    if (f_lo > 0) == (f_hi > 0):
        raise ValueError(f"no sign change on [{lo}, {hi}]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0) == (f_lo > 0):
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def breakeven(inp: ProjectInputs, path: str, metric: str = "project_npv", target: float = 0.0,
              lo: float = 0.0, hi: float = 1.0, tol: float = 1e-6) -> float:
    """Value of ``path`` in [lo, hi] at which ``metric`` equals ``target``."""
    try:
        return solve(lambda x: evaluate(with_params(inp, {path: x})).metrics[metric] - target,
                     lo, hi, tol)
    except ValueError:
        raise ValueError(f"{metric} does not cross {target} for {path} in [{lo}, {hi}]") from None


def bess_value(inp: ProjectInputs, metric: str = "project_npv") -> float:
    """Metric with the battery minus the same metric for PV alone."""
    pv_only = with_params(inp, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0})
    return evaluate(inp).metrics[metric] - evaluate(pv_only).metrics[metric]


# ---------------------------------------------------------------------- #
# Monte Carlo
# ---------------------------------------------------------------------- #
@dataclass
class MCSpec:
    """Input distributions. Triangular = (low, mode, high) multipliers on the base value."""
    yield_sigma: float = 0.06                       # normal, around 1.0 (long-term resource)
    pv_capex: tuple = (0.90, 1.00, 1.15)
    bess_capex: tuple = (0.85, 1.00, 1.20)
    opex: tuple = (0.90, 1.00, 1.25)
    escalation_sigma: float = 0.015                 # normal, absolute, on tariff.escalation
    interest_sigma: float = 0.010                   # normal, absolute, on interest rate
    metrics: tuple = field(default=("project_npv", "project_irr", "equity_npv",
                                    "equity_irr", "lcoe", "min_dscr"))


def monte_carlo(inp: ProjectInputs, n: int = 500, seed: int = 0,
                spec: MCSpec | None = None) -> pd.DataFrame:
    """Joint uncertainty run. Inputs are sampled independently; one row per draw."""
    spec = spec or MCSpec()
    rng = np.random.default_rng(seed)
    yield_mult = np.clip(rng.normal(1.0, spec.yield_sigma, n), 0.5, 1.5)
    pv_capex = rng.triangular(*spec.pv_capex, n)
    bess_capex = rng.triangular(*spec.bess_capex, n)
    opex = rng.triangular(*spec.opex, n)
    esc = inp.tariff.escalation + rng.normal(0.0, spec.escalation_sigma, n)
    rate = np.clip(inp.finance.interest_rate + rng.normal(0.0, spec.interest_sigma, n), 0, None)

    energy = simulate_lifetime_batch(inp, yield_mult)       # one vectorised dispatch
    rows = []
    for i in range(n):
        case = with_params(inp, {
            "pv.capex_per_kwp": inp.pv.capex_per_kwp * pv_capex[i],
            "bess.capex_per_kwh": inp.bess.capex_per_kwh * bess_capex[i],
            "bess.capex_per_kw": inp.bess.capex_per_kw * bess_capex[i],
            "pv.opex_per_kwp_yr": inp.pv.opex_per_kwp_yr * opex[i],
            "tariff.escalation": float(esc[i]),
            "finance.interest_rate": float(rate[i]),
        })
        e = energy.draw(i)
        m = compute_metrics(case, e, build_cashflows(case, e))
        rows.append({"yield_mult": yield_mult[i], "pv_capex_mult": pv_capex[i],
                     "bess_capex_mult": bess_capex[i], "opex_mult": opex[i],
                     "escalation": esc[i], "interest_rate": rate[i],
                     **{k: m[k] for k in spec.metrics}})
    return pd.DataFrame(rows)


def mc_summary(draws: pd.DataFrame, metric: str = "project_npv") -> dict:
    """Exceedance statistics: P90 is the value exceeded in 90 % of draws."""
    x = draws[metric].dropna().to_numpy()
    return {
        "metric": metric,
        "p90": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p10": float(np.percentile(x, 90)),
        "mean": float(x.mean()),
        "prob_negative": float((x < 0).mean()),
        "draws": int(x.size),
    }
