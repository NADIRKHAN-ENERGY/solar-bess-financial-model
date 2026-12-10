"""Hourly PV and load shapes (8760 values, each normalised to sum to 1).

The PV shape comes from solar geometry and a simple clear-sky model, with
seeded day-to-day cloud variability. It fixes *when* energy arrives; *how much*
is set by ``pv.specific_yield``. For bankable work, replace it with measured or
satellite-derived data via ``pv.profile_csv`` (PVGIS, Global Solar Atlas, SAM).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HOURS = 8760
_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_DAY_MONTH = np.repeat(np.arange(1, 13), _MONTH_DAYS)        # month of each day
HOUR_OF_DAY = np.arange(HOURS) % 24
DAY_OF_YEAR = np.arange(HOURS) // 24                          # 0..364


def hour_mask(window: list[int] | None) -> np.ndarray:
    """Boolean 8760 mask for a ``[start, end)`` local-hour window (may wrap midnight)."""
    if window is None:
        return np.ones(HOURS, dtype=bool)
    start, end = int(window[0]) % 24, int(window[1]) % 24
    if start == end:
        return np.zeros(HOURS, dtype=bool)
    if start < end:
        return (HOUR_OF_DAY >= start) & (HOUR_OF_DAY < end)
    return (HOUR_OF_DAY >= start) | (HOUR_OF_DAY < end)


def _load_csv(path: str, base_dir: str) -> np.ndarray:
    p = Path(path)
    if not p.is_absolute():
        p = Path(base_dir) / p
    values = np.loadtxt(p, delimiter=",", skiprows=1, usecols=-1, ndmin=1)
    if values.size != HOURS:
        raise ValueError(f"{p} must contain {HOURS} hourly rows, found {values.size}")
    if values.min() < 0 or values.sum() <= 0:
        raise ValueError(f"{p} must be non-negative with a positive total")
    return values / values.sum()


def sun_vectors(latitude: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit sun vector per hour as (up, toward-equator, east) components."""
    day = DAY_OF_YEAR + 1
    solar_time = HOUR_OF_DAY + 0.5
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + day) / 365)
    hour_angle = np.radians(15.0 * (solar_time - 12.0))
    phi = np.radians(latitude)
    up = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    south = np.cos(decl) * np.cos(hour_angle) * np.sin(phi) - np.sin(decl) * np.cos(phi)
    east = -np.cos(decl) * np.sin(hour_angle)
    return up, south, east


def pv_shape(latitude: float, mounting: str = "fixed", tilt: float | None = None,
             cloudy_months: list[int] | None = None, seed: int = 42,
             profile_csv: str | None = None, base_dir: str = ".") -> np.ndarray:
    """Normalised hourly plane-of-array shape."""
    if profile_csv:
        return _load_csv(profile_csv, base_dir)

    up, south, east = sun_vectors(latitude)
    daylight = up > 0.02
    elev_deg = np.degrees(np.arcsin(np.clip(up, 0, 1)))
    air_mass = 1.0 / (np.clip(up, 0.02, 1) + 0.50572 * (elev_deg + 6.07995) ** -1.6364)  # Kasten-Young
    dni = np.where(daylight, 1353.0 * 0.7 ** (air_mass ** 0.678), 0.0)  # Meinel
    dhi = 0.1 * dni

    if mounting == "single_axis":        # horizontal north-south axis, ideal tracking
        cos_inc = np.sqrt(up ** 2 + east ** 2)
        sky_view = 0.95
    else:                                # fixed tilt facing the equator
        beta = np.radians(abs(latitude) if tilt is None else tilt)
        cos_inc = up * np.cos(beta) + south * np.sin(beta)
        sky_view = (1 + np.cos(beta)) / 2
    poa = dni * np.clip(cos_inc, 0, None) + dhi * sky_view
    poa = np.where(daylight, poa, 0.0)

    # day-to-day cloudiness: most days clear, a seeded minority overcast
    rng = np.random.default_rng(seed)
    cloud = rng.beta(1.3, 5.0, 365)
    if cloudy_months:
        cloud = np.where(np.isin(_DAY_MONTH, cloudy_months), cloud * 2.0, cloud)
    clearness = 1.0 - 0.85 * np.clip(cloud, 0, 1)
    poa = poa * clearness[DAY_OF_YEAR]
    return poa / poa.sum()


def load_shape(profile: str = "industrial_two_shift", weekend_days: int = 1,
               weekend_factor: float = 0.5, seed: int = 42,
               profile_csv: str | None = None, base_dir: str = ".") -> np.ndarray:
    """Normalised hourly load shape."""
    if profile_csv:
        return _load_csv(profile_csv, base_dir)

    h = HOUR_OF_DAY
    if profile == "industrial_two_shift":
        daily = np.where((h >= 6) & (h < 22), 1.0, 0.45)
    elif profile == "commercial":
        daily = np.where((h >= 9) & (h < 18), 1.0,
                         np.where((h >= 7) & (h < 21), 0.5, 0.25))
    elif profile == "flat":
        daily = np.ones(HOURS)
    else:
        raise ValueError(f"unknown load profile: {profile}")

    weekday = DAY_OF_YEAR % 7
    weekend = weekday >= 7 - int(weekend_days)
    shape = daily * np.where(weekend, weekend_factor, 1.0)
    rng = np.random.default_rng(seed + 1)
    shape = shape * np.clip(rng.normal(1.0, 0.03, HOURS), 0.8, 1.2)
    return shape / shape.sum()
