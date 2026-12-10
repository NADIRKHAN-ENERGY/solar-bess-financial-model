import numpy as np
import pytest

from sbfm import (ProjectInputs, bess_sizing, breakeven, evaluate, get_param, mc_summary,
                  monte_carlo, tornado, with_params)
from sbfm.cli import run_case


def test_with_params_copies_and_validates(btm):
    changed = with_params(btm, {"pv.capex_per_kwp": 999.0})
    assert get_param(changed, "pv.capex_per_kwp") == 999.0
    assert get_param(btm, "pv.capex_per_kwp") == 600
    with pytest.raises(AttributeError):
        with_params(btm, {"pv.no_such_field": 1})
    with pytest.raises(ValueError):
        with_params(btm, {"finance.debt_fraction": 1.2})


def test_unknown_yaml_field_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        ProjectInputs.from_dict({"pv": {"capacity_kwp": 1, "specific_yield": 1,
                                        "capex_per_kwp": 1, "opex_per_kwp_yr": 1, "typo": 1},
                                 "tariff": {"mode": "ppa"}})


def test_tornado_directions(btm):
    t = tornado(btm, "project_npv").set_index("input")
    assert t.loc["PV capex", "high_input"] < t.attrs["base"] < t.loc["PV capex", "low_input"]
    assert t.loc["Grid tariff", "high_input"] > t.attrs["base"] > t.loc["Grid tariff", "low_input"]
    assert t.loc["PV yield", "high_input"] > t.loc["PV yield", "low_input"]
    assert "Interest rate" not in t.index            # project NPV is unlevered
    assert "Interest rate" in tornado(btm, "equity_irr")["input"].values
    assert t["swing"].is_monotonic_decreasing


def test_breakeven_round_trip(ppa):
    price = breakeven(ppa, "tariff.ppa_price", "equity_irr", 0.10, lo=0.001, hi=0.50)
    assert evaluate(with_params(ppa, {"tariff.ppa_price": price})).metrics["equity_irr"] \
        == pytest.approx(0.10, abs=1e-4)
    with pytest.raises(ValueError):
        breakeven(ppa, "tariff.ppa_price", "equity_irr", 0.10, lo=0.0001, hi=0.0002)


def test_bess_sizing_starts_from_pv_only(btm):
    s = bess_sizing(btm, [0, 200, 400])
    assert s.loc[0, "npv_vs_pv_only"] == pytest.approx(0.0)
    assert s.loc[2, "project_npv"] == pytest.approx(evaluate(btm).metrics["project_npv"])


def test_monte_carlo_is_reproducible_and_ordered(btm):
    a, b = monte_carlo(btm, 40, seed=7), monte_carlo(btm, 40, seed=7)
    assert a.equals(b)
    s = mc_summary(a, "project_npv")
    assert s["p90"] <= s["p50"] <= s["p10"]
    assert 0.0 <= s["prob_negative"] <= 1.0
    assert np.corrcoef(a["yield_mult"], a["project_npv"])[0, 1] > 0


@pytest.mark.parametrize("case", ["pakistan_ci_net_billing.yaml", "saudi_utility_pv_bess.yaml"])
def test_shipped_cases_run_end_to_end(case, cases_dir, tmp_path):
    r = run_case(cases_dir / case, tmp_path, mc_draws=20, make_plots=True)
    m = r["result"].metrics
    assert m["capex"] > 0 and np.isfinite(m["project_npv"]) and m["lcoe"] > 0
    for name in ("cashflows.csv", "metrics.json", "tornado.csv", "cashflow.png", "tornado.png"):
        assert (tmp_path / name).stat().st_size > 0
