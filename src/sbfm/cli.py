"""Command line: ``python -m sbfm cases/<case>.yaml --out outputs/<name>``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import plots
from .analysis import bess_sizing, evaluate, mc_summary, monte_carlo, tornado
from .config import BEHIND_THE_METER, ProjectInputs
from .dispatch import simulate_hourly


def format_metrics(m: dict, currency: str) -> str:
    def money(v):
        return f"{currency} {v:,.0f}"

    def pct(v):
        return "n/a" if v != v else f"{v:.1%}"

    def yrs(v):
        return "never" if v != v else f"{v:.1f} years"

    rows = [
        ("Total capex", money(m["capex"])),
        ("Project NPV", money(m["project_npv"])),
        ("Project IRR", pct(m["project_irr"])),
        ("Equity NPV", money(m["equity_npv"])),
        ("Equity IRR", pct(m["equity_irr"])),
        ("LCOE", f"{currency} {m['lcoe']:.4f} per kWh"),
        ("Simple payback", yrs(m["payback_years"])),
        ("Discounted payback", yrs(m["discounted_payback_years"])),
        ("Minimum DSCR", "n/a" if m["min_dscr"] != m["min_dscr"] else f"{m['min_dscr']:.2f}x"),
        ("Average DSCR", "n/a" if m["avg_dscr"] != m["avg_dscr"] else f"{m['avg_dscr']:.2f}x"),
        ("Year-1 generation", f"{m['year1_generation_kwh'] / 1000:,.0f} MWh"),
        ("Year-1 exported share", pct(m["year1_export_share"])),
        ("Year-1 curtailed share", pct(m["year1_curtailed_share"])),
        ("Battery cycles per year", f"{m['year1_bess_cycles']:.0f}"),
    ]
    if "year1_self_sufficiency" in m:
        rows.append(("Load met by PV + battery", pct(m["year1_self_sufficiency"])))
    width = max(len(a) for a, _ in rows)
    return "\n".join(f"{a:<{width}}  {b}" for a, b in rows)


def run_case(case: str | Path, out: str | Path | None = None, mc_draws: int = 500,
             make_plots: bool = True) -> dict:
    """Run one case end to end; write tables and charts to ``out`` when given."""
    inp = ProjectInputs.from_yaml(case)
    cur = inp.finance.currency
    res = evaluate(inp)
    torn = tornado(inp, "project_npv")
    draws = monte_carlo(inp, mc_draws) if mc_draws else None
    summary = mc_summary(draws, "project_npv") if draws is not None else None

    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        res.cashflows.to_csv(out / "cashflows.csv", float_format="%.2f")
        torn.to_csv(out / "tornado.csv", index=False, float_format="%.2f")
        (out / "metrics.json").write_text(json.dumps(
            {"case": inp.name, "metrics": res.metrics, "monte_carlo_npv": summary}, indent=2))
        if draws is not None:
            draws.to_csv(out / "monte_carlo.csv", index=False, float_format="%.6g")
        if make_plots:
            plots.cumulative_cashflow(res.cashflows, cur, "Cumulative cash flow",
                                      out / "cashflow.png")
            plots.tornado_chart(torn, cur, "Project NPV sensitivity", out / "tornado.png")
            if draws is not None:
                plots.monte_carlo_hist(draws, summary, cur,
                                       f"Project NPV, {len(draws)} Monte Carlo draws",
                                       out / "monte_carlo.png")
            if inp.bess.enabled:
                plots.dispatch_week(simulate_hourly(inp), 120, "Dispatch, one week in May",
                                    inp.tariff.mode == BEHIND_THE_METER, out / "dispatch.png")
                sizes = [inp.bess.energy_kwh * f for f in (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)]
                plots.bess_sizing_chart(bess_sizing(inp, sizes), cur,
                                        "Value of the battery by size", out / "bess_sizing.png")
    return {"inputs": inp, "result": res, "tornado": torn, "draws": draws, "mc": summary}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sbfm", description="Solar + BESS financial model")
    p.add_argument("case", help="path to a case YAML file")
    p.add_argument("--out", help="folder for CSV, JSON and PNG outputs")
    p.add_argument("--mc", type=int, default=500, help="Monte Carlo draws (0 to skip)")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")                       # write files; never open a window

    r = run_case(a.case, a.out, a.mc, not a.no_plots)
    inp, cur = r["inputs"], r["inputs"].finance.currency
    print(f"\n{inp.name}\n{'-' * len(inp.name)}")
    print(format_metrics(r["result"].metrics, cur))
    if r["mc"]:
        s = r["mc"]
        print(f"\nMonte Carlo project NPV ({s['draws']} draws): "
              f"P90 {cur} {s['p90']:,.0f} | P50 {cur} {s['p50']:,.0f} | "
              f"P10 {cur} {s['p10']:,.0f} | P(NPV < 0) {s['prob_negative']:.0%}")
    if a.out:
        print(f"\nOutputs written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
