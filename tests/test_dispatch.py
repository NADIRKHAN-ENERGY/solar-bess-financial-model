import numpy as np
import pytest

from sbfm import simulate_hourly, simulate_lifetime, with_params
from sbfm.profiles import HOURS, hour_mask, load_shape, pv_shape


def test_hour_mask_handles_wraparound():
    assert hour_mask([18, 22])[:24].sum() == 4
    wrapped = hour_mask([22, 2])[:24]
    assert wrapped.sum() == 4 and wrapped[23] and wrapped[1] and not wrapped[12]
    assert hour_mask(None).all()


@pytest.mark.parametrize("mounting", ["fixed", "single_axis"])
def test_pv_shape_is_normalised_and_dark_at_night(mounting):
    s = pv_shape(30.0, mounting)
    assert s.shape == (HOURS,) and s.min() >= 0
    assert s.sum() == pytest.approx(1.0)
    assert s.reshape(365, 24)[:, [0, 1, 2, 3, 22, 23]].sum() == 0
    assert np.array_equal(s, pv_shape(30.0, mounting))          # seeded, reproducible


def test_tracking_spreads_output_across_the_day():
    fixed, tracked = pv_shape(24.0, "fixed"), pv_shape(24.0, "single_axis")
    assert tracked.max() < fixed.max()


def test_load_shape_weekend_is_lower():
    s = load_shape("industrial_two_shift", weekend_days=1, weekend_factor=0.4).reshape(365, 24)
    daily = s.sum(axis=1)
    assert daily[6] < 0.5 * daily[0]
    assert s.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("case", ["btm", "ppa"])
def test_energy_balance_closes(case, request):
    inp = request.getfixturevalue(case)
    e = simulate_lifetime(inp)
    assert np.allclose(e.pv_gen + e.discharge_out,
                       e.to_load + e.to_grid + e.charge_in + e.curtailed)
    assert np.all(e.discharge_out <= e.charge_in * inp.bess.round_trip_efficiency + 1e-6)
    assert e.pv_gen[0] == pytest.approx(inp.pv.capacity_kwp * inp.pv.specific_yield)
    assert e.pv_gen[1] == pytest.approx(e.pv_gen[0] * (1 - inp.pv.degradation))


def test_load_is_fully_served(btm):
    e = simulate_lifetime(btm)
    assert np.allclose(e.to_load + e.grid_import, btm.load.annual_kwh)


def test_state_of_charge_stays_within_limits(btm):
    h = simulate_hourly(btm)
    b = btm.bess
    assert h["soc"].min() >= b.min_soc * b.energy_kwh - 1e-6
    assert h["soc"].max() <= b.energy_kwh + 1e-6
    assert h[["charge", "discharge"]].max().max() <= b.power_kw + 1e-9
    assert not ((h["charge"] > 0) & (h["discharge"] > 0)).any()
    outside_peak = ~hour_mask(b.discharge_hours)
    assert h.loc[outside_peak, "discharge"].sum() == 0


def test_battery_moves_solar_into_the_peak(btm):
    with_bess = simulate_lifetime(btm)
    without = simulate_lifetime(with_params(btm, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0}))
    assert without.discharge_out.sum() == 0 and without.charge_in.sum() == 0
    assert with_bess.to_load_peak[0] > without.to_load_peak[0]
    assert with_bess.to_grid[0] < without.to_grid[0]


def test_battery_stays_idle_when_shifting_does_not_pay(btm):
    idle = with_params(btm, {"tariff.export_rate": 0.19})   # 0.19 > 0.88 * 0.20
    assert simulate_lifetime(idle).charge_in.sum() == 0


def test_export_limit_is_respected_and_clipping_is_stored(ppa):
    h = simulate_hourly(ppa)
    limit = ppa.tariff.export_limit_kw
    assert (h["export"] + h["discharge"]).max() <= limit + 1e-6
    assert h["pv"].max() > limit                              # the case does clip
    no_bess = with_params(ppa, {"bess.energy_kwh": 0.0, "bess.power_kw": 0.0})
    assert simulate_lifetime(ppa).curtailed[0] < simulate_lifetime(no_bess).curtailed[0]
    assert simulate_lifetime(ppa).grid_premium[0] > 0


def test_battery_capacity_fades_and_resets_on_replacement(btm):
    faded = simulate_lifetime(with_params(btm, {"bess.capacity_fade": 0.10}))
    assert faded.discharge_out[4] < faded.discharge_out[0]
    renewed = simulate_lifetime(with_params(btm, {"bess.capacity_fade": 0.10,
                                                  "bess.replacement_year": 3}))
    assert renewed.discharge_out[3] > renewed.discharge_out[2]
