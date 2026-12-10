from pathlib import Path

import matplotlib
import pytest

from sbfm import ProjectInputs

matplotlib.use("Agg")
CASES = Path(__file__).resolve().parents[1] / "cases"


def _btm(**bess):
    return ProjectInputs.from_dict({
        "name": "test btm",
        "pv": {"capacity_kwp": 500, "specific_yield": 1500, "latitude": 31,
               "capex_per_kwp": 600, "opex_per_kwp_yr": 10, "degradation": 0.01},
        "bess": {"energy_kwh": 400, "power_kw": 200, "capex_per_kwh": 150,
                 "discharge_hours": [18, 22], **bess},
        "load": {"annual_kwh": 900_000, "profile": "commercial"},
        "tariff": {"mode": "behind_the_meter", "import_offpeak": 0.10, "import_peak": 0.20,
                   "peak_hours": [18, 22], "export_rate": 0.03, "escalation": 0.02},
        "finance": {"project_life": 6, "discount_rate": 0.08, "cost_of_equity": 0.12,
                    "debt_fraction": 0.5, "interest_rate": 0.06, "debt_tenor": 4,
                    "tax_rate": 0.25, "depreciation_years": 5, "opex_escalation": 0.02},
    })


def _ppa():
    return ProjectInputs.from_dict({
        "name": "test ppa",
        "pv": {"capacity_kwp": 1300, "specific_yield": 2200, "latitude": 24,
               "mounting": "single_axis", "capex_per_kwp": 600, "opex_per_kwp_yr": 9},
        "bess": {"energy_kwh": 1000, "power_kw": 250, "capex_per_kwh": 140,
                 "charge_hours": [9, 15], "discharge_hours": [18, 23]},
        "tariff": {"mode": "ppa", "ppa_price": 0.03, "premium_hours": [18, 23],
                   "premium_multiplier": 3.0, "export_limit_kw": 800},
        "finance": {"project_life": 5, "discount_rate": 0.07, "debt_fraction": 0.7,
                    "interest_rate": 0.05, "debt_tenor": 5, "tax_rate": 0.2},
    })


@pytest.fixture(scope="session")
def btm():
    return _btm()


@pytest.fixture(scope="session")
def ppa():
    return _ppa()


@pytest.fixture(scope="session")
def cases_dir():
    return CASES
