"""Static charts (matplotlib). One measure per axis; colour encodes series identity only."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # fixed categorical order

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
})


def _scale(values, currency: str) -> tuple[float, str]:
    """Pick a readable unit for money values."""
    top = float(np.nanmax(np.abs(np.asarray(values, dtype=float))))
    for factor, name in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if top >= factor:
            return factor, f"{currency} {name}"
    return 1.0, currency


def _finish(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160)
        plt.close(fig)
    return fig


def cumulative_cashflow(cf: pd.DataFrame, currency: str, title: str, path=None):
    project, equity = cf["project_fcf"].cumsum(), cf["equity_cf"].cumsum()
    k, unit = _scale(pd.concat([project, equity]), currency)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(0, color=INK_2, linewidth=0.8)
    upper = "project" if project.iloc[-1] >= equity.iloc[-1] else "equity"
    for name, series, colour, label in (("project", project, BLUE, "Project (before financing)"),
                                        ("equity", equity, ORANGE, "Equity (after debt service)")):
        ax.plot(series.index, series / k, color=colour, label=label)
        ax.annotate(f"{series.iloc[-1] / k:,.1f}", (series.index[-1], series.iloc[-1] / k),
                    xytext=(6, 3 if name == upper else -3), textcoords="offset points",
                    va="bottom" if name == upper else "top", color=INK)
    ax.set(title=title, xlabel="Project year", ylabel=f"Cumulative cash flow, {unit}")
    ax.set_xlim(0, cf.index[-1] + 2)
    ax.legend(loc="upper left")
    return _finish(fig, path)


def tornado_chart(df: pd.DataFrame, currency: str, title: str, path=None, percent: bool = False):
    base = df.attrs["base"]
    k, unit = (0.01, "%") if percent else _scale(
        np.concatenate([df["low_input"], df["high_input"], [base]]), currency)
    d = df.iloc[::-1]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(d) + 1.6))
    ax.barh(y, (d["low_input"] - base) / k, left=base / k, height=0.56, color=BLUE,
            label="Input at low value")
    ax.barh(y, (d["high_input"] - base) / k, left=base / k, height=0.56, color=ORANGE,
            label="Input at high value")
    ax.axvline(base / k, color=INK, linewidth=1)
    ax.set_yticks(y, [f"{a}  ({b})" for a, b in zip(d["input"], d["range"])])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set(title=title, xlabel=f"{unit}  (base case {base / k:,.1f})")
    ax.legend(loc="lower right")
    return _finish(fig, path)


def monte_carlo_hist(draws: pd.DataFrame, summary: dict, currency: str, title: str,
                     path=None, percent: bool = False):
    x = draws[summary["metric"]].dropna().to_numpy()
    k, unit = (0.01, "%") if percent else _scale(x, currency)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(x / k, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    for i, key in enumerate(("p90", "p50", "p10")):
        v = summary[key] / k
        ax.axvline(v, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(v, top * (1.16 - 0.055 * i), f" {key.upper()}  {v:,.1f}", color=INK,
                ha="left", va="center", fontsize=9)
    ax.set(title=title, xlabel=unit, ylabel="Number of draws")
    return _finish(fig, path)


def dispatch_week(hourly: pd.DataFrame, start_day: int, title: str, btm: bool, path=None):
    """Seven days of power flows (top) and battery state of charge (bottom)."""
    w = hourly.iloc[start_day * 24:(start_day + 7) * 24]
    x = np.arange(len(w)) / 24.0
    k, unit = (1000.0, "MW") if w["pv"].max() >= 10_000 else (1.0, "kW")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    ax.plot(x, w["pv"] / k, color=BLUE, label="PV output")
    second = w["load"] if btm else w["export"] + w["discharge"]
    ax.plot(x, second / k, color=ORANGE, label="Site load" if btm else "Delivered to grid")
    ax.plot(x, (w["discharge"] - w["charge"]) / k, color=AQUA,
            label="Battery (+ discharge, − charge)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set(title=title, ylabel=unit)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    ax2.fill_between(x, w["soc"] / k, color=AQUA, alpha=0.25, linewidth=0)
    ax2.plot(x, w["soc"] / k, color=AQUA, linewidth=1.5)
    ax2.set(ylabel=f"State of charge, {unit}h", xlabel="Day", xlim=(0, 7))
    ax2.set_xticks(np.arange(0.5, 7), [f"{i + 1}" for i in range(7)])
    ax2.set_ylim(bottom=0)
    fig.align_ylabels()
    return _finish(fig, path)


def bess_sizing_chart(df: pd.DataFrame, currency: str, title: str, path=None):
    k, unit = _scale(df["npv_vs_pv_only"], currency)
    big = df["bess_kwh"].max() >= 10_000
    x = df["bess_kwh"] / (1000.0 if big else 1.0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.plot(x, df["npv_vs_pv_only"] / k, color=BLUE, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    best = df["npv_vs_pv_only"].idxmax()
    if df["bess_kwh"][best] == 0:
        ax.text(0.03, 0.07, "PV alone is best: every battery size lowers NPV",
                transform=ax.transAxes, color=INK)
    else:
        ax.annotate(f"best: {x[best]:,.0f} {'MWh' if big else 'kWh'}",
                    (x[best], df["npv_vs_pv_only"][best] / k), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK)
    ax.set(title=title, xlabel=f"Battery capacity, {'MWh' if big else 'kWh'}",
           ylabel=f"NPV added by the battery, {unit}")
    return _finish(fig, path)


def line_chart(x, series: dict, title: str, xlabel: str, ylabel: str, path=None,
               reference: tuple[float, str] | None = None):
    """Up to three labelled lines, with an optional horizontal reference level."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (label, y), colour in zip(series.items(), (BLUE, ORANGE, AQUA)):
        ax.plot(x, y, color=colour, label=label)
    if reference:
        ax.axhline(reference[0], color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(x[-1], reference[0], reference[1] + " ", color=INK, ha="right", va="bottom",
                fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if len(series) > 1:
        ax.legend(loc="upper left")
    return _finish(fig, path)
