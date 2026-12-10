"""Typed project inputs and YAML loading.

Every number the model uses lives in one of these dataclasses, so a case file
(YAML) is a complete, auditable statement of assumptions.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml

BEHIND_THE_METER = "behind_the_meter"
PPA = "ppa"


@dataclass
class PVConfig:
    capacity_kwp: float
    specific_yield: float            # kWh per kWp in year 1 (P50)
    capex_per_kwp: float
    opex_per_kwp_yr: float
    latitude: float = 30.0           # degrees north
    mounting: str = "fixed"          # "fixed" or "single_axis"
    tilt: Optional[float] = None     # degrees; defaults to latitude for fixed tilt
    degradation: float = 0.005       # fraction of output lost per year
    cloudy_months: list[int] = field(default_factory=list)  # e.g. [7, 8] for monsoon
    profile_csv: Optional[str] = None  # optional 8760-row hourly shape (any units)


@dataclass
class BESSConfig:
    energy_kwh: float = 0.0
    power_kw: float = 0.0
    capex_per_kwh: float = 0.0
    capex_per_kw: float = 0.0
    opex_pct_capex: float = 0.015    # annual O&M as a fraction of BESS capex
    round_trip_efficiency: float = 0.88
    min_soc: float = 0.10            # fraction of capacity kept in reserve
    capacity_fade: float = 0.02      # fraction of capacity lost per year
    replacement_year: Optional[int] = None
    replacement_cost_fraction: float = 0.5   # of original BESS capex, nominal
    charge_hours: Optional[list[int]] = None     # [start, end) local hour; None = any
    discharge_hours: Optional[list[int]] = None  # None = peak / premium window

    @property
    def enabled(self) -> bool:
        return self.energy_kwh > 0 and self.power_kw > 0

    @property
    def capex(self) -> float:
        return self.energy_kwh * self.capex_per_kwh + self.power_kw * self.capex_per_kw


@dataclass
class LoadConfig:
    annual_kwh: float
    profile: str = "industrial_two_shift"   # or "commercial", "flat"
    weekend_days: int = 1
    weekend_factor: float = 0.5
    profile_csv: Optional[str] = None


@dataclass
class TariffConfig:
    mode: str                         # "behind_the_meter" or "ppa"
    escalation: float = 0.0           # annual escalation of import tariff / PPA price
    # behind-the-meter (net billing)
    import_offpeak: float = 0.0
    import_peak: float = 0.0
    peak_hours: list[int] = field(default_factory=lambda: [18, 22])
    export_rate: float = 0.0
    export_escalation: float = 0.0
    # PPA
    ppa_price: float = 0.0
    premium_hours: Optional[list[int]] = None
    premium_multiplier: float = 1.0
    # grid connection limit at the point of interconnection (both modes)
    export_limit_kw: Optional[float] = None


@dataclass
class FinanceConfig:
    currency: str = "USD"
    project_life: int = 25
    discount_rate: float = 0.08      # nominal WACC: project NPV and LCOE
    cost_of_equity: float = 0.12     # nominal: equity NPV
    debt_fraction: float = 0.0
    interest_rate: float = 0.0
    debt_tenor: int = 10
    tax_rate: float = 0.0
    depreciation_years: int = 10     # straight-line
    opex_escalation: float = 0.0     # inflation applied to O&M
    other_capex: float = 0.0         # development, grid connection, contingency


@dataclass
class ProjectInputs:
    name: str
    pv: PVConfig
    tariff: TariffConfig
    finance: FinanceConfig
    bess: BESSConfig = field(default_factory=BESSConfig)
    load: Optional[LoadConfig] = None
    seed: int = 42
    base_dir: str = "."               # folder that relative CSV paths resolve against

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        t, f, b = self.tariff, self.finance, self.bess
        if t.mode not in (BEHIND_THE_METER, PPA):
            raise ValueError(f"tariff.mode must be '{BEHIND_THE_METER}' or '{PPA}'")
        if t.mode == BEHIND_THE_METER and self.load is None:
            raise ValueError("behind_the_meter mode needs a load section")
        if self.pv.mounting not in ("fixed", "single_axis"):
            raise ValueError("pv.mounting must be 'fixed' or 'single_axis'")
        if self.pv.capacity_kwp <= 0 or self.pv.specific_yield <= 0:
            raise ValueError("pv.capacity_kwp and pv.specific_yield must be positive")
        if not 0 < b.round_trip_efficiency <= 1:
            raise ValueError("bess.round_trip_efficiency must be in (0, 1]")
        if not 0 <= b.min_soc < 1:
            raise ValueError("bess.min_soc must be in [0, 1)")
        if not 0 <= f.debt_fraction < 1:
            raise ValueError("finance.debt_fraction must be in [0, 1)")
        if f.debt_fraction > 0 and not 1 <= f.debt_tenor <= f.project_life:
            raise ValueError("finance.debt_tenor must be within the project life")
        if f.project_life < 1 or f.depreciation_years < 1:
            raise ValueError("project_life and depreciation_years must be >= 1")
        if b.replacement_year is not None and not 1 <= b.replacement_year < f.project_life:
            raise ValueError("bess.replacement_year must fall inside the project life")

    @property
    def capex(self) -> float:
        return (self.pv.capacity_kwp * self.pv.capex_per_kwp
                + self.bess.capex + self.finance.other_capex)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, d: dict[str, Any], base_dir: str = ".") -> "ProjectInputs":
        d = copy.deepcopy(d)

        def build(klass, section):
            known = {f.name for f in fields(klass)}
            unknown = set(section) - known
            if unknown:
                raise ValueError(f"unknown {klass.__name__} field(s): {sorted(unknown)}")
            return klass(**section)

        return cls(
            name=d.get("name", "unnamed project"),
            pv=build(PVConfig, d["pv"]),
            bess=build(BESSConfig, d.get("bess") or {}),
            load=build(LoadConfig, d["load"]) if d.get("load") else None,
            tariff=build(TariffConfig, d["tariff"]),
            finance=build(FinanceConfig, d.get("finance") or {}),
            seed=int(d.get("seed", 42)),
            base_dir=base_dir,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProjectInputs":
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh), base_dir=str(path.parent))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------- #
# Dotted-path access, used by sensitivity, Monte Carlo and breakeven runs
# ---------------------------------------------------------------------- #
def get_param(inp: ProjectInputs, path: str) -> Any:
    obj: Any = inp
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def with_params(inp: ProjectInputs, changes: dict[str, Any]) -> ProjectInputs:
    """Return a validated deep copy of ``inp`` with ``{"pv.capex_per_kwp": x}`` applied."""
    new = copy.deepcopy(inp)
    for path, value in changes.items():
        *parents, leaf = path.split(".")
        obj: Any = new
        for part in parents:
            obj = getattr(obj, part)
        if not hasattr(obj, leaf):
            raise AttributeError(f"no such parameter: {path}")
        setattr(obj, leaf, value)
    new.validate()
    return new
