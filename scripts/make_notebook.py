"""Build and execute notebooks/walkthrough.ipynb (needs: pip install jupyter)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Solar + BESS financial model: walkthrough\n\n"
       "A factory in Punjab has a 1 MWp rooftop array. Under Pakistan's 2026 net-billing rules, "
       "surplus solar earns about PKR 11/kWh while evening peak power costs PKR 35.68/kWh. "
       "Does a battery that moves the surplus into the peak pay for itself?"),
    code("%matplotlib inline\nimport sys\nsys.path.insert(0, '../src')\n"
         "import pandas as pd\n"
         "from sbfm import (ProjectInputs, bess_sizing, bess_value, evaluate, mc_summary,\n"
         "                  monte_carlo, plots, simulate_hourly, solve, tornado, with_params)\n\n"
         "case = ProjectInputs.from_yaml('../cases/pakistan_ci_net_billing.yaml')\n"
         "pv_only = with_params(case, {'bess.energy_kwh': 0.0, 'bess.power_kw': 0.0})"),
    md("## 1. Headline metrics\n\nEvery assumption sits in the YAML case file. "
       "`evaluate` runs the hourly dispatch for each project year, then the cash-flow waterfall."),
    code("keys = ['capex', 'project_npv', 'project_irr', 'equity_irr', 'lcoe', 'payback_years',\n"
         "        'min_dscr', 'year1_export_share', 'year1_self_sufficiency', 'year1_bess_cycles']\n"
         "a, b = evaluate(pv_only), evaluate(case)\n"
         "pd.DataFrame({'PV only': a.metrics, 'PV + battery': b.metrics}).loc[keys].round(3)"),
    md("## 2. What the battery does hour by hour\n\nPV serves the load first. Surplus charges "
       "the battery, which is held back for the 18:00-22:00 tariff peak."),
    code("plots.dispatch_week(simulate_hourly(case), 123, 'One week in May', btm=True);"),
    md("## 3. The cash-flow waterfall"),
    code("b.cashflows[['revenue', 'opex', 'ebitda', 'tax_levered', 'cfads', 'principal',\n"
         "             'interest', 'equity_cf', 'dscr']].head(9).round(2)"),
    code("plots.cumulative_cashflow(b.cashflows, 'PKR', 'Cumulative cash flow, PV + battery');"),
    md("## 4. Is the battery worth it, and at what price?"),
    code("sizes = bess_sizing(case, [0, 250, 500, 750, 1000, 1500, 2000], duration_h=2.0)\n"
         "plots.bess_sizing_chart(sizes, 'PKR', 'NPV added by a 2-hour battery, by size');"),
    code("breakeven_capex = solve(\n"
         "    lambda c: bess_value(with_params(case, {'bess.capex_per_kwh': c})), 2_000, 60_000)\n"
         "print(f'Battery value today: PKR {bess_value(case) / 1e6:,.1f} million')\n"
         "print(f'Breakeven battery capex: PKR {breakeven_capex:,.0f} per kWh')"),
    md("## 5. Sensitivity and uncertainty"),
    code("t = tornado(case, 'project_npv')\n"
         "plots.tornado_chart(t, 'PKR', 'What moves project NPV');"),
    code("draws = monte_carlo(case, 1000, seed=0)\n"
         "s = mc_summary(draws, 'project_npv')\n"
         "plots.monte_carlo_hist(draws, s, 'PKR', 'Project NPV across 1,000 draws');\n"
         "s"),
    md("**Reading the result.** Solar alone is strongly profitable; the battery lowers project "
       "NPV at today's assumed price and breaks even only when its installed cost roughly "
       "halves. The model values energy shifting only: it gives the battery no credit for "
       "backup during outages, which is often the real reason to buy one."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NotebookClient(nb, timeout=300, kernel_name="python3",
               resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks" / "walkthrough.ipynb")
print("wrote notebooks/walkthrough.ipynb")
