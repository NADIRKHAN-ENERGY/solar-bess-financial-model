import numpy as np
import pytest

from sbfm import EnergyResult, build_cashflows, compute_metrics, irr, npv, with_params
from sbfm.finance import annuity_schedule, payback_year, tax_with_loss_carry_forward


def test_npv_discounts_from_year_one():
    assert npv(0.10, [-100, 110]) == pytest.approx(0.0)
    assert npv(0.0, [-100, 40, 40, 40]) == pytest.approx(20.0)


def test_irr_known_values():
    assert irr([-100, 110]) == pytest.approx(0.10, abs=1e-9)
    assert irr([-100, 60, 60]) == pytest.approx(0.1306624, abs=1e-6)
    flows = [-1000, 200, 300, 400, 500]
    assert npv(irr(flows), flows) == pytest.approx(0.0, abs=1e-6)


def test_irr_is_nan_without_a_sign_change():
    assert np.isnan(irr([-100, -5, -5]))


def test_irr_is_negative_when_cash_is_not_recovered():
    flows = [-100, 30, 30, 30]
    assert irr(flows) < 0
    assert npv(irr(flows), flows) == pytest.approx(0.0, abs=1e-6)


def test_annuity_repays_principal_with_level_payments():
    interest, principal = annuity_schedule(1000.0, 0.08, 10)
    assert principal.sum() == pytest.approx(1000.0)
    assert np.allclose(interest + principal, 1000 * 0.08 / (1 - 1.08 ** -10))
    assert interest[0] == pytest.approx(80.0)
    zero_i, zero_p = annuity_schedule(1000.0, 0.0, 4)
    assert zero_i.sum() == 0 and np.allclose(zero_p, 250.0)


def test_tax_losses_carry_forward():
    tax = tax_with_loss_carry_forward(np.array([-100.0, 50.0, 100.0]), 0.30)
    assert tax == pytest.approx([0.0, 0.0, 15.0])


def test_payback_interpolates_within_the_year():
    assert payback_year([-100, 40, 40, 40]) == pytest.approx(2.5)
    assert np.isnan(payback_year([-100, 10, 10]))


def _flat_energy(years, kwh):
    z = np.zeros(years)
    return EnergyResult(pv_gen=z + kwh, to_load_peak=z, to_load_offpeak=z, grid_premium=z,
                        grid_base=z + kwh, charge_in=z, discharge_out=z, curtailed=z,
                        grid_import=z, annual_load=0.0)


def test_lcoe_matches_hand_calculation(ppa):
    inp = with_params(ppa, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0,
                            "finance.opex_escalation": 0.0, "finance.tax_rate": 0.0})
    n, r, kwh = inp.finance.project_life, inp.finance.discount_rate, 2_000_000.0
    energy = _flat_energy(n, kwh)
    m = compute_metrics(inp, energy, build_cashflows(inp, energy))
    annuity = (1 - (1 + r) ** -n) / r
    opex = inp.pv.capacity_kwp * inp.pv.opex_per_kwp_yr
    assert m["lcoe"] == pytest.approx((inp.capex + opex * annuity) / (kwh * annuity))


def test_selling_at_lcoe_gives_zero_pre_tax_npv(ppa):
    inp = with_params(ppa, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0,
                            "finance.tax_rate": 0.0, "tariff.premium_multiplier": 1.0})
    energy = _flat_energy(inp.finance.project_life, 2_000_000.0)
    lcoe = compute_metrics(inp, energy, build_cashflows(inp, energy))["lcoe"]
    at_lcoe = with_params(inp, {"tariff.ppa_price": lcoe})
    m = compute_metrics(at_lcoe, energy, build_cashflows(at_lcoe, energy))
    assert m["project_npv"] == pytest.approx(0.0, abs=1e-3)


def test_cashflow_identities(btm):
    from sbfm import evaluate
    cf = evaluate(btm).cashflows
    ops = cf.iloc[1:]
    assert np.allclose(ops["ebitda"], ops["revenue"] - ops["opex"])
    assert np.allclose(ops["equity_cf"], ops["cfads"] - ops["interest"] - ops["principal"])
    assert np.allclose(ops["project_fcf"], ops["ebitda"] - ops["tax_unlevered"] - ops["capex"])
    assert cf["principal"].sum() == pytest.approx(btm.capex * btm.finance.debt_fraction)
    assert cf.loc[0, "equity_cf"] == pytest.approx(-btm.capex * (1 - btm.finance.debt_fraction))
    assert cf["depreciation"].sum() == pytest.approx(btm.capex)
    y1 = cf.loc[1]
    assert y1["dscr"] == pytest.approx(y1["cfads"] / (y1["interest"] + y1["principal"]))
    assert cf["dscr"].notna().sum() == btm.finance.debt_tenor


def test_without_debt_equity_equals_project(btm):
    from sbfm import evaluate
    r = evaluate(with_params(btm, {"finance.debt_fraction": 0.0}))
    assert np.allclose(r.cashflows["equity_cf"], r.cashflows["project_fcf"])
    assert r.metrics["equity_irr"] == pytest.approx(r.metrics["project_irr"])
    assert np.isnan(r.metrics["min_dscr"])


def test_battery_replacement_is_paid_and_depreciated(btm):
    from sbfm import evaluate
    inp = with_params(btm, {"bess.replacement_year": 3, "bess.replacement_cost_fraction": 0.5})
    cf = evaluate(inp).cashflows
    assert cf.loc[3, "capex"] == pytest.approx(inp.bess.capex * 0.5)
    assert cf.loc[4, "depreciation"] > cf.loc[3, "depreciation"]
