"""
sector_tda.py: a first pass at topological data analysis (TDA) of sector co-movement.

Question: each week, do the nine original SPDR sector ETFs form "loops" in
correlation space (persistent H1 features)? And does a loop signal carry
anything beyond what plain average correlation, or the absorption ratio,
already tells you?

Pipeline (one row per Friday, 1999 -> today):
    60 trading days of daily log returns
      -> 9x9 correlation matrix rho
      -> distance matrix d = sqrt(2(1 - rho))
      -> Vietoris-Rips persistent homology (ripser), dims 0 and 1
      -> record: total H1 persistence, number of H1 bars, longest H1 bar,
                 average off-diagonal correlation,
                 absorption ratio (top-2 eigenvalue share of the covariance)

Setup
    pip install numpy pandas matplotlib yfinance ripser

Usage
    python sector_tda.py                      # download with yfinance, then run everything
    python sector_tda.py --fetch-only         # just save sector_closes.csv
    python sector_tda.py --csv sector_closes.csv
    python sector_tda.py --friday 2008-10-10  # change the hand-checked Friday
    python sector_tda.py --universe dow30     # optional comparison run
    python sector_tda.py --simulate           # synthetic data, pipeline test only

Outputs go to ./out_<universe>/ (or ./out_SIMULATED/); report.html opens in your browser
(print it to PDF from Chrome for the paged version).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from ripser import ripser

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

# Dow 30 as of late 2025; check current membership before relying on it.
# Using today's members for the whole history adds survivorship bias. That is
# acceptable for a comparison run and should be stated as a caveat.
DOW30 = ["AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
         "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK",
         "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT"]

START = "1998-12-01"
WINDOW = 60            # trading days per Friday window
AR_K = 2               # eigenvectors in the absorption ratio (~1/5 of 9 assets)

# Peak-to-trough S&P 500 drawdowns to shade (closing-price dates).
DECLINES = {
    "Dot-com 2000-02": ("2000-03-24", "2002-10-09"),
    "GFC 2007-09":     ("2007-10-09", "2009-03-09"),
    "COVID 2020":      ("2020-02-19", "2020-03-23"),
    "2022 bear":       ("2022-01-03", "2022-10-12"),
}


# --------------------------------------------------------------------------
# Step 1: sanity check that ripser finds one long loop on a circle
# --------------------------------------------------------------------------
def circle_test(n: int = 100, noise: float = 0.05, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, noise, (n, 2))
    h1 = ripser(X, maxdim=1)["dgms"][1]
    life = np.sort(h1[:, 1] - h1[:, 0])[::-1]
    print(f"[circle test] {len(h1)} H1 bars; longest lifetimes: {np.round(life[:3], 3)}")
    assert life[0] > 1.0 and (len(life) == 1 or life[1] < 0.2), "circle test failed"
    print("[circle test] OK: one long-lived H1 bar, everything else is noise\n")


# --------------------------------------------------------------------------
# Step 2: data
# --------------------------------------------------------------------------
def download_closes(tickers: list[str], path: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(tickers, start=START, auto_adjust=True, progress=False)["Close"]
    df = df[tickers].dropna(how="all")
    if df.empty:
        sys.exit("yfinance returned nothing. Export closes by hand from Yahoo "
                 "and pass --csv path (columns = tickers, index = date).")
    df.to_csv(path)
    print(f"Saved {df.shape[0]} rows x {df.shape[1]} tickers to {path}")
    return df


def load_closes(path: str, tickers: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    missing = [t for t in tickers if t not in df.columns]
    if missing:
        sys.exit(f"{path} is missing columns: {missing}")
    return df[tickers].sort_index()


def simulate_closes(tickers: list[str], seed: int = 1) -> pd.DataFrame:
    """Synthetic prices with a one-factor structure whose loading jumps in
    'crisis' windows. This exists only to test the code, not to produce findings."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(START, "2026-12-04")
    n, k = len(idx), len(tickers)
    stress = np.zeros(n)
    for a, b in DECLINES.values():
        stress[(idx >= a) & (idx <= b)] = 1.0
    beta = 0.45 + 0.4 * stress                       # factor loading rises in stress
    vol = 0.01 * (1 + 1.5 * stress)
    m = rng.normal(0, 1, n)
    # a weak ring structure: each sector also shares a shock with its neighbour
    ring = rng.normal(0, 1, (n, k))
    idio = 0.6 * ring + 0.4 * np.roll(ring, 1, axis=1)
    r = (beta[:, None] * m[:, None] + np.sqrt(1 - beta[:, None] ** 2) * idio) * vol[:, None]
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=tickers)


def log_returns(closes: pd.DataFrame) -> pd.DataFrame:
    return np.log(closes).diff().iloc[1:]


# --------------------------------------------------------------------------
# Core measures for one window
# --------------------------------------------------------------------------
def corr_to_dist(rho: np.ndarray) -> np.ndarray:
    D = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, None))
    np.fill_diagonal(D, 0.0)
    return D


def window_measures(R: pd.DataFrame, k: int = AR_K) -> dict:
    R = R.dropna(axis=1)                         # matters only for the Dow run
    X = R.values
    rho = np.corrcoef(X, rowvar=False)
    D = corr_to_dist(rho)
    dgms = ripser(D, distance_matrix=True, maxdim=1)["dgms"]
    h1 = dgms[1]
    life = h1[:, 1] - h1[:, 0] if len(h1) else np.array([])

    n = rho.shape[0]
    off = rho[~np.eye(n, dtype=bool)]
    ev = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1]

    return {
        "h1_total": float(life.sum()),
        "h1_count": int(len(life)),
        "h1_max": float(life.max()) if len(life) else 0.0,
        "avg_corr": float(off.mean()),
        "absorption": float(ev[:k].sum() / ev.sum()),
        "mean_dist": float(D[~np.eye(n, dtype=bool)].mean()),
        "n_assets": n,
    }


# --------------------------------------------------------------------------
# Step 3: one Friday by hand
# --------------------------------------------------------------------------
def one_friday(rets: pd.DataFrame, friday: str, outdir: str) -> dict:
    end = rets.index[rets.index <= pd.Timestamp(friday)][-1]
    i = rets.index.get_loc(end)
    W = rets.iloc[i - WINDOW + 1: i + 1]
    rho = W.corr().values
    D = corr_to_dist(rho)
    dgms = ripser(D, distance_matrix=True, maxdim=1)["dgms"]
    tick = list(W.columns)
    cut = np.sqrt(2 * (1 - 0.7))
    edges = sorted([(tick[a], tick[b], rho[a, b]) for a in range(len(tick))
                    for b in range(a + 1, len(tick)) if rho[a, b] > 0.7],
                   key=lambda e: -e[2])
    bars = [(float(b), float(d)) for b, d in dgms[1]]

    lines = []
    p = lines.append
    p(f"Window: {W.index[0].date()} -> {W.index[-1].date()} ({len(W)} trading days)\n")
    p("Correlation matrix rho:")
    p(pd.DataFrame(rho, index=tick, columns=tick).round(2).to_string())
    p("\nDistance matrix d = sqrt(2(1-rho)):")
    p(pd.DataFrame(D, index=tick, columns=tick).round(3).to_string())
    p(f"\nCorrelation 0.7 <=> distance {cut:.4f}. Pairs above 0.7 (edges present at d={cut:.3f}):")
    for a, b, r in edges:
        p(f"  {a}-{b}: rho={r:.3f}, d={np.sqrt(2*(1-r)):.3f}")
    if not edges:
        p("  (none)")
    p("\nH0 bars (birth, death): components merging as the distance grows")
    p(np.round(dgms[0], 3).__str__())
    p("\nH1 bars (birth, death): loops")
    for b, d in bars:
        p(f"  born {b:.3f} (rho={1-b*b/2:.3f}), dies {d:.3f} (rho={1-d*d/2:.3f}), "
          f"lifetime {d-b:.3f}")
    if not bars:
        p("  none: every cycle is filled by a triangle the moment it closes")
    measures = window_measures(W)
    p(f"\nAll window measures: {measures}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(outdir, f"friday_{end.date()}.txt"), "w") as f:
        f.write(text + "\n")
    return {"end": end, "start": W.index[0], "tickers": tick, "rho": rho, "D": D,
            "dgms": dgms, "edges": edges, "bars": bars, "measures": measures}


# --------------------------------------------------------------------------
# Step 4: every Friday
# --------------------------------------------------------------------------
def friday_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each week ending Friday (Thursday when Friday is a holiday)."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W-FRI")).max().values)


def run_all_fridays(rets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pos = {d: i for i, d in enumerate(rets.index)}
    for f in friday_dates(rets.index):
        i = pos[f]
        if i < WINDOW - 1:
            continue
        W = rets.iloc[i - WINDOW + 1: i + 1]
        W = W.loc[:, W.notna().all()]
        if W.shape[1] < 4:
            continue
        rows.append({"date": f, **window_measures(W)})
    return pd.DataFrame(rows).set_index("date")


# --------------------------------------------------------------------------
# Step 5: plots (print style: white background, serif type, 6.5 in wide, 300 dpi)
# --------------------------------------------------------------------------
COLORS = {"h1_total": "#257de0", "avg_corr": "#f47230", "absorption": "#00b894"}
YLABELS = {"h1_total": "Total $H_1$\npersistence",
           "avg_corr": "Average\ncorrelation",
           "absorption": f"Absorption ratio\n(top {AR_K})"}
SHADE = "#9a9a9a"
INK, INK2, GRID = "#111111", "#444444", "#ececec"
DPI = 300
WIDTH_IN = 6.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Charter", "Bitstream Charter", "Georgia", "Times New Roman",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def shade(ax):
    for a, b in DECLINES.values():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=SHADE, alpha=0.15, lw=0)


def plot_timeline(df: pd.DataFrame, path: str) -> None:
    smooth = df.rolling(4, min_periods=1).mean()
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH_IN, 5.6), sharex=True)
    for ax, col in zip(axes, ["h1_total", "avg_corr", "absorption"]):
        c = COLORS[col]
        ax.plot(df.index, df[col], color=c, lw=0.35, alpha=0.35)
        ax.plot(smooth.index, smooth[col], color=c, lw=0.9)
        ax.set_ylabel(YLABELS[col])
        shade(ax)
    top = axes[0].get_ylim()[1]
    for name, (a, b) in DECLINES.items():
        right = name.startswith("COVID")
        axes[0].text(pd.Timestamp(a), top, (name + " ") if right else (" " + name),
                     fontsize=6.5, va="top", ha="right" if right else "left",
                     color=INK2, style="italic")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.7))
    ax = axes[0]
    in_dec = pd.Series(False, index=df.index)
    for a, b in DECLINES.values():
        in_dec |= (df.index >= a) & (df.index <= b)
    ax.scatter(df.loc[~in_dec, "avg_corr"], df.loc[~in_dec, "h1_total"], s=4,
               color=COLORS["h1_total"], alpha=0.45, lw=0, label="Outside declines")
    ax.scatter(df.loc[in_dec, "avg_corr"], df.loc[in_dec, "h1_total"], s=6,
               color=COLORS["avg_corr"], alpha=0.75, lw=0, marker="D",
               label="Inside declines")
    ax.set_xlabel("Average pairwise correlation")
    ax.set_ylabel("Total $H_1$ persistence")
    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.18, 1.02, "(a)", transform=ax.transAxes, fontsize=8)
    ax = axes[1]
    counts = df["h1_count"].value_counts().sort_index()
    pct = counts.values / len(df) * 100
    ax.bar(counts.index.astype(str), pct, color=COLORS["h1_total"], width=0.65)
    for x, v in zip(counts.index.astype(str), pct):
        ax.text(x, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5,
                color=INK)
    ax.set_xlabel("Number of $H_1$ bars (loops)")
    ax.set_ylabel("Share of Fridays (%)")
    ax.grid(axis="x", visible=False)
    ax.text(-0.18, 1.02, "(b)", transform=ax.transAxes, fontsize=8)
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_friday(info: dict, path: str) -> None:
    tick, rho, dgms = info["tickers"], info["rho"], info["dgms"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.0),
                             gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    im = ax.imshow(rho, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tick)), tick, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(tick)), tick, fontsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if len(tick) <= 12:
        for a in range(len(tick)):
            for b in range(len(tick)):
                if a != b:
                    ax.text(b, a, f"{rho[a, b]:.2f}", ha="center", va="center",
                            fontsize=5.2, color="white" if rho[a, b] > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6)
    ax.text(-0.25, 1.03, "(a)", transform=ax.transAxes, fontsize=8)

    ax = axes[1]
    h0 = dgms[0][np.isfinite(dgms[0][:, 1])]
    h1 = dgms[1]
    hi = max([1.5] + list(h0[:, 1]) + (list(h1[:, 1]) if len(h1) else []))
    ax.plot([0, hi * 1.05], [0, hi * 1.05], color=INK2, lw=0.6, ls="--")
    ax.scatter(h0[:, 0], h0[:, 1], s=14, color=COLORS["h1_total"],
               edgecolor="white", lw=0.6, label="$H_0$ (clusters merge)")
    if len(h1):
        ax.scatter(h1[:, 0], h1[:, 1], s=18, color=COLORS["avg_corr"], marker="D",
                   edgecolor="white", lw=0.6, label="$H_1$ (loops)")
    ax.set_xlim(-0.03, hi * 1.05)
    ax.set_ylim(0, hi * 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Birth (threshold $\varepsilon$)")
    ax.set_ylabel(r"Death (threshold $\varepsilon$)")
    ax.legend(frameon=False, loc="lower right")
    ax.text(-0.22, 1.03, "(b)", transform=ax.transAxes, fontsize=8)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------------------
# Step 6: numbers
# --------------------------------------------------------------------------
def trailing_z(s: pd.Series, weeks: int = 52) -> pd.Series:
    mu = s.shift(1).rolling(weeks, min_periods=26).mean()
    sd = s.shift(1).rolling(weeks, min_periods=26).std()
    return (s - mu) / sd


def decline_table(df: pd.DataFrame) -> pd.DataFrame:
    """For each decline and each measure: value 13 weeks before the peak, value
    at the peak, extreme inside the decline (and weeks after the peak), and the
    first week from 26 weeks before the peak to the trough when the measure's
    4-week mean sat 2+ standard deviations from its trailing 52-week mean in
    the 'stress' direction (correlation and absorption up, H1 down)."""
    rows = []
    sm = df.rolling(4, min_periods=1).mean()
    sign = {"h1_total": -1, "avg_corr": 1, "absorption": 1}
    z = {c: trailing_z(sm[c]) * sign[c] for c in sign}
    for name, (a, b) in DECLINES.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        pre = (None if a < df.index[0] + pd.Timedelta(weeks=13)
               else df.index[df.index <= a - pd.Timedelta(weeks=13)][-1])
        at = df.index[df.index <= a][-1] if (df.index <= a).any() else df.index[0]
        inside = df.loc[a:b]
        for c in ["h1_total", "avg_corr", "absorption"]:
            ext_date = inside[c].idxmin() if c == "h1_total" else inside[c].idxmax()
            zz = z[c].loc[a - pd.Timedelta(weeks=26): b]
            hit = zz[zz >= 2]
            rows.append({
                "decline": name, "measure": c,
                "13w_before": None if pre is None else round(df.at[pre, c], 3),
                "at_peak": round(df.at[at, c], 3),
                "extreme_in_decline": round(inside[c].loc[ext_date], 3),
                "extreme_weeks_after_peak": int((ext_date - a).days // 7),
                "first_stress_z2_weeks_vs_peak": (None if hit.empty else
                                                  int((hit.index[0] - a).days // 7)),
            })
    out = pd.DataFrame(rows)
    out["first_stress_z2_weeks_vs_peak"] = out["first_stress_z2_weeks_vs_peak"].astype("Int64")
    return out


def compute_stats(df: pd.DataFrame) -> dict:
    in_dec = pd.Series(False, index=df.index)
    for a, b in DECLINES.values():
        in_dec |= (df.index >= a) & (df.index <= b)
    d = df[["h1_total", "avg_corr", "absorption"]].diff().dropna()
    norm = df["h1_total"] / df["mean_dist"]
    sp = lambda x, y: df[x].corr(df[y], method="spearman")
    return {
        "n": len(df), "first": df.index[0].date(), "last": df.index[-1].date(),
        "counts": df["h1_count"].value_counts().sort_index(),
        "share_0_1": float((df["h1_count"] <= 1).mean()),
        "median_count": float(df["h1_count"].median()),
        "median_h1": float(df["h1_total"].median()),
        "median_max": float(df["h1_max"].median()),
        "pear_h1_corr": df["h1_total"].corr(df["avg_corr"]),
        "spear_h1_corr": sp("h1_total", "avg_corr"),
        "pear_h1_ar": df["h1_total"].corr(df["absorption"]),
        "spear_h1_ar": sp("h1_total", "absorption"),
        "pear_corr_ar": df["avg_corr"].corr(df["absorption"]),
        "spear_corr_ar": sp("avg_corr", "absorption"),
        "chg_corr": d["h1_total"].corr(d["avg_corr"]),
        "r2": df["h1_total"].corr(df["avg_corr"]) ** 2,
        "scale_free": norm.corr(df["avg_corr"], method="spearman"),
        "zero_in": float((df.loc[in_dec, "h1_count"] == 0).mean()),
        "zero_out": float((df.loc[~in_dec, "h1_count"] == 0).mean()),
        "h1_in": float(df.loc[in_dec, "h1_total"].mean()),
        "h1_out": float(df.loc[~in_dec, "h1_total"].mean()),
        "corr_in": float(df.loc[in_dec, "avg_corr"].mean()),
        "corr_out": float(df.loc[~in_dec, "avg_corr"].mean()),
        "table": decline_table(df),
    }


def summary_text(s: dict) -> str:
    out = []
    p = out.append
    n = s["n"]
    p(f"Fridays analysed: {n}  ({s['first']} -> {s['last']})")
    p("H1 bar count distribution: " +
      ", ".join(f"{k} loops: {v} ({v/n:.0%})" for k, v in s["counts"].items()))
    p(f"Median total H1 persistence: {s['median_h1']:.4f}; "
      f"median longest bar: {s['median_max']:.4f}")
    p(f"corr(h1_total, avg_corr): Pearson {s['pear_h1_corr']:+.2f}, Spearman {s['spear_h1_corr']:+.2f}")
    p(f"corr(h1_total, absorption): Pearson {s['pear_h1_ar']:+.2f}, Spearman {s['spear_h1_ar']:+.2f}")
    p(f"corr(avg_corr, absorption): Pearson {s['pear_corr_ar']:+.2f}, Spearman {s['spear_corr_ar']:+.2f}")
    p(f"corr of weekly CHANGES (h1_total, avg_corr): {s['chg_corr']:+.2f}")
    p(f"R^2 of h1_total on avg_corr (linear): {s['r2']:.2f}")
    p(f"Scale-free check: corr(h1_total / mean distance, avg_corr): Spearman {s['scale_free']:+.2f}")
    p(f"Share of Fridays with zero loops: inside declines {s['zero_in']:.0%}, "
      f"outside {s['zero_out']:.0%}")
    p(f"Mean total H1 persistence: inside declines {s['h1_in']:.4f}, outside {s['h1_out']:.4f}")
    p(f"Mean avg correlation: inside {s['corr_in']:.3f}, outside {s['corr_out']:.3f}")
    p("\nTiming around each decline (weeks relative to the S&P peak; negative = before):")
    p(s["table"].to_string(index=False))
    return "\n".join(out)


# --------------------------------------------------------------------------
# Step 7: HTML report (print-ready: Letter pages, serif type, booktabs tables)
# --------------------------------------------------------------------------
def _img(path: str) -> str:
    import base64
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def _tk(t: str) -> str:
    """Ticker in monospace."""
    return f"<code>{t}</code>"


def _bt_table(header: list[str], rows: list[list[str]], numeric: list[bool],
              group_starts: set[int] | None = None, cls: str = "") -> str:
    """Booktabs-style table: three rules, no vertical lines, numbers right-aligned."""
    al = lambda j: ' class="num"' if numeric[j] else ""
    head = "".join(f"<th{al(j)}>{h}</th>" for j, h in enumerate(header))
    body = []
    for i, r in enumerate(rows):
        rcls = ' class="grp"' if group_starts and i in group_starts and i > 0 else ""
        body.append(f"<tr{rcls}>" + "".join(f"<td{al(j)}>{c}</td>"
                                          for j, c in enumerate(r)) + "</tr>")
    return (f'<table class="bt {cls}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def write_report(s: dict, info: dict, outdir: str, universe: str, simulated: bool,
                 author: str) -> str:
    import datetime as dt
    from html import escape

    today = dt.date.today()
    date_str = f"{today:%B} {today.day}, {today.year}"
    f2 = lambda x: f"{x:+.2f}".replace("-", "−")
    pct = lambda x: f"{x:.0%}"
    H1 = "H<sub>1</sub>"
    n_assets = info["measures"]["n_assets"]
    tickers = info["tickers"]

    if universe == "sectors":
        subject = "Nine SPDR Sector ETFs"
        universe_txt = (f"the nine original Select Sector SPDR ETFs "
                        f"({', '.join(_tk(t) for t in tickers)})")
    else:
        subject = "Dow 30 Stocks"
        universe_txt = ("the current 30 members of the Dow Jones Industrial Average "
                        "(today's membership applied to the full history)")
    title = f"Persistent Homology of Co-movement in {subject}"
    run_head = "Persistent Homology of Co-movement — " + subject
    data_note = ("<p class=\"meta\"><em>Simulated data: this document tests the "
                 "pipeline; none of its figures describe real markets.</em></p>"
                 if simulated else "")
    source = ("synthetic one-factor prices generated by the script" if simulated else
              "daily adjusted closing prices from Yahoo Finance (via <code>yfinance</code>)")

    counts = s["counts"]
    share0 = counts.get(0, 0) / s["n"]
    abstract = (
        f"Using {source} for {universe_txt}, I compute Vietoris–Rips persistent "
        f"homology each Friday on the {WINDOW}-trading-day correlation distance "
        f"<i>d</i> = √(2(1 − ρ)), giving {s['n']:,} weekly windows from {s['first']} "
        f"to {s['last']}. I compare total {H1} persistence with average pairwise "
        f"correlation and the absorption ratio. The assets formed no loop on "
        f"{pct(share0)} of Fridays and at most one loop on {pct(s['share_0_1'])}. "
        f"Total {H1} persistence had a Spearman correlation of {f2(s['spear_h1_corr'])} "
        f"with average correlation (<i>R</i><sup>2</sup> = {s['r2']:.2f}), while average "
        f"correlation and the absorption ratio were nearly interchangeable (Spearman "
        f"{f2(s['spear_corr_ar'])}).")

    # ---- Table 1: summary ------------------------------------------------
    t1_rows = [
        ["Weekly windows (Fridays)", f"{s['n']:,}"],
        ["Assets per window", f"{n_assets}"],
        ["Median number of loops per Friday", f"{s['median_count']:.0f}"],
        ["Fridays with no loop", pct(share0)],
        ["Fridays with at most one loop", pct(s["share_0_1"])],
        [f"Spearman ρ, total {H1} vs. average correlation", f2(s["spear_h1_corr"])],
        [f"Pearson <i>r</i>, total {H1} vs. average correlation", f2(s["pear_h1_corr"])],
        [f"<i>R</i><sup>2</sup>, total {H1} on average correlation", f"{s['r2']:.2f}"],
        ["Correlation of weekly changes, same pair", f2(s["chg_corr"])],
        [f"Scale-free check: Spearman ρ, {H1} ÷ mean distance vs. avg. correlation",
         f2(s["scale_free"])],
        ["Spearman ρ, average correlation vs. absorption ratio", f2(s["spear_corr_ar"])],
        [f"Mean total {H1} persistence, inside / outside declines",
         f"{s['h1_in']:.3f} / {s['h1_out']:.3f}"],
        ["Mean average correlation, inside / outside declines",
         f"{s['corr_in']:.2f} / {s['corr_out']:.2f}"],
        ["Fridays with no loop, inside / outside declines",
         f"{pct(s['zero_in'])} / {pct(s['zero_out'])}"],
    ]
    table1 = _bt_table(["Quantity", "Value"], t1_rows, [False, True])

    # ---- Table 2: decline timing -----------------------------------------
    mname = {"h1_total": f"Total {H1} persistence", "avg_corr": "Average correlation",
             "absorption": "Absorption ratio"}
    fmt3 = lambda v: "–" if pd.isna(v) else f"{v:.3f}"
    fmti = lambda v: "–" if pd.isna(v) else f"{int(v)}".replace("-", "−")
    t2_rows, starts, last = [], set(), None
    for i, r in s["table"].iterrows():
        first = r["decline"] != last
        if first:
            starts.add(len(t2_rows))
        last = r["decline"]
        t2_rows.append([escape(r["decline"]) if first else "", mname[r["measure"]],
                        fmt3(r["13w_before"]), fmt3(r["at_peak"]),
                        fmt3(r["extreme_in_decline"]),
                        fmti(r["extreme_weeks_after_peak"]),
                        fmti(r["first_stress_z2_weeks_vs_peak"])])
    table2 = _bt_table(["Decline", "Measure", "13 wk before", "At peak", "Extreme",
                        "Wk to extreme", "First 2σ move (wk)"],
                       t2_rows, [False, False, True, True, True, True, True], starts,
                       cls="timing")

    # ---- Section 4: worked example ----------------------------------------
    m = info["measures"]
    edges = info["edges"]
    edge_txt = ("; ".join(f"{_tk(a)}–{_tk(b)} ({r:.2f})" for a, b, r in edges)
                if edges else "none")
    bars = sorted(info["bars"], key=lambda x: x[1] - x[0], reverse=True)
    if bars:
        t3_rows = [[f"{b:.3f}", f"{1-b*b/2:.3f}", f"{d:.3f}", f"{1-d*d/2:.3f}",
                    f"{d-b:.3f}"] for b, d in bars]
        table3 = ('<div class="tblock"><p class="tcap"><span>Table 3.</span> '
                  f'{H1} bars for the window ending {info["end"].date()}, longest first. '
                  'Each threshold is shown as a distance and as the equivalent '
                  'correlation.</p>' +
                  _bt_table(["Birth <i>d</i>", "Birth ρ", "Death <i>d</i>", "Death ρ",
                             "Lifetime"], t3_rows, [True] * 5) + "</div>")
        loop_sentence = (f"Ripser finds {len(bars)} loop(s) in this window, with total "
                         f"persistence {m['h1_total']:.3f} (Table 3).")
    else:
        table3 = ""
        loop_sentence = ("Ripser finds no loops in this window: every cycle is filled "
                         "by triangles at the threshold where it closes.")
    h0 = info["dgms"][0][:, 1]
    h0_txt = ", ".join(f"{x:.3f}" for x in h0[np.isfinite(h0)])

    decl_txt = "; ".join(f"{escape(k)}: {a} to {b}" for k, (a, b) in DECLINES.items())

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
@page {{
  size: letter; margin: 1in 1in 0.9in 1in;
  @top-center {{ content: "{escape(run_head)}"; font: italic 8.5pt Charter, Georgia, serif; color: #444; }}
  @bottom-center {{ content: "Page " counter(page) " of " counter(pages); font: 8.5pt Charter, Georgia, serif; color: #444; }}
}}
@page :first {{ @top-center {{ content: none; }} @bottom-center {{ content: none; }} }}
html {{ background: #fff; }}
body {{ margin: 0; background: #fff; color: #111;
  font-family: Charter, "Bitstream Charter", "Iowan Old Style", Georgia, "Times New Roman", serif;
  font-size: 11pt; line-height: 1.45; -webkit-font-smoothing: antialiased; }}
main {{ max-width: 6.5in; margin: 0 auto; padding: 0.9in 0 1in; }}
@media print {{ main {{ padding: 0; }} }}
h1 {{ font-size: 17pt; font-weight: bold; line-height: 1.25; margin: 0 0 6pt; }}
.meta {{ margin: 0 0 2pt; font-size: 10.5pt; }}
hr {{ border: 0; border-top: 0.75px solid #111; margin: 12pt 0 12pt; }}
.abstract {{ font-style: italic; margin: 0 0.35in 18pt; font-size: 10.5pt; text-align: justify; }}
.abstract b {{ font-style: normal; }}
h2 {{ font-size: 12pt; font-weight: bold; margin: 20pt 0 6pt; break-after: avoid; }}
h3 {{ font-size: 11pt; font-weight: normal; font-style: italic; margin: 14pt 0 4pt; break-after: avoid; }}
p {{ margin: 0 0 8pt; text-align: justify; hyphens: auto; }}
code {{ font-family: "SF Mono", Menlo, Consolas, "Liberation Mono", monospace; font-size: 0.86em; }}
figure {{ margin: 12pt 0 14pt; break-inside: avoid; }}
figure img {{ width: 100%; display: block; }}
figcaption {{ font-size: 9.5pt; margin-top: 6pt; text-align: justify; }}
figcaption span, .tcap span {{ font-weight: bold; }}
.tblock {{ margin: 12pt 0 14pt; break-inside: avoid; }}
.tcap {{ font-size: 9.5pt; margin: 0 0 4pt; text-align: left; }}
table.bt {{ width: 100%; border-collapse: collapse; font-size: 9.5pt;
  font-variant-numeric: tabular-nums lining-nums;
  border-top: 1.5px solid #000; border-bottom: 1.5px solid #000; }}
table.bt thead th {{ font-weight: normal; text-align: left; vertical-align: bottom;
  border-bottom: 0.75px solid #000; padding: 4pt 6pt; }}
table.bt td {{ padding: 2.5pt 6pt; vertical-align: top; }}
table.bt tbody tr:first-child td {{ padding-top: 5pt; }}
table.bt tbody tr:last-child td {{ padding-bottom: 5pt; }}
table.bt tr.grp td {{ padding-top: 8pt; }}
table.bt .num {{ text-align: right; white-space: nowrap; }}
table.bt.timing {{ font-size: 9pt; }}
table.bt.timing td:nth-child(-n+2) {{ white-space: nowrap; }}
table.bt.timing td, table.bt.timing th {{ padding-left: 4pt; padding-right: 4pt; }}
.tnote {{ font-size: 9pt; margin-top: 4pt; text-align: justify; }}
dl {{ margin: 0 0 8pt; }}
dt {{ font-style: italic; }}
dd {{ margin: 0 0 6pt 0.3in; }}
</style></head><body><main>

<h1>{escape(title)}</h1>
<p class="meta">{escape(author)}</p>
<p class="meta">{date_str}</p>
{data_note}
<hr>
<p class="abstract"><b>Abstract.</b> {abstract}</p>

<h2>1. Summary</h2>
<div class="tblock">
<p class="tcap"><span>Table 1.</span> Summary statistics over all weekly windows.
Declines are the four S&amp;P 500 peak-to-trough periods listed in Section 2.</p>
{table1}
</div>

<h2>2. Data and Method</h2>
<p>The data are {source} for {universe_txt}. Prices are converted to daily log
returns. Each Friday (or the last trading day of that week), I take the
{WINDOW} trading days ending that day and compute the {n_assets}×{n_assets}
correlation matrix ρ. Each correlation is converted to a distance
<i>d</i> = √(2(1 − ρ)), which is the Euclidean distance between the two assets'
demeaned, unit-normalized return vectors. A correlation of 0.7 corresponds to
<i>d</i> ≈ 0.775.</p>
<p>On this distance matrix I compute Vietoris–Rips persistent homology in
dimensions 0 and 1 with <code>ripser</code>. As the threshold ε grows, an edge joins
two assets once <i>d</i> ≤ ε, and a triangle is filled once all three of its edges
are present. A loop ({H1} class) is born when a cycle of edges closes without a
filling, and dies when added edges let triangles fill it. Three quantities are
recorded each week:</p>
<dl>
<dt>Total {H1} persistence</dt>
<dd>The sum of (death − birth) over all {H1} bars, in distance units.</dd>
<dt>Average correlation</dt>
<dd>The mean of the off-diagonal entries of ρ.</dd>
<dt>Absorption ratio</dt>
<dd>The share of total variance explained by the top {AR_K} eigenvectors of the
covariance matrix, following Kritzman et al. (2011), computed here on the same
{WINDOW}-day window.</dd>
</dl>
<p>The shaded declines are S&amp;P 500 peak-to-trough periods ({decl_txt}).
As a check on scale, total {H1} persistence is also divided by the mean
pairwise distance; if this ratio no longer tracks average correlation, any
relationship in the raw series reflects the overall shrinking of distances rather
than a change in shape.</p>

<h2>3. Results</h2>
<h3>3.1 The three measures over time</h3>
<figure>
<img src="{_img(os.path.join(outdir, 'timeline.png'))}" alt="Time series of total H1 persistence, average correlation and absorption ratio">
<figcaption><span>Figure 1.</span> Total {H1} persistence, average pairwise
correlation and absorption ratio for each Friday, {s['first']} to {s['last']}.
Thin lines show weekly values and thick lines a four-week moving average. Gray
bands mark the four S&amp;P 500 declines.</figcaption>
</figure>

<h3>3.2 Loops and correlation</h3>
<p>Across all weeks, total {H1} persistence has a Spearman correlation of
{f2(s['spear_h1_corr'])} with average correlation (Pearson {f2(s['pear_h1_corr'])},
<i>R</i><sup>2</sup> = {s['r2']:.2f}). Week-to-week changes in the two series
correlate at {f2(s['chg_corr'])}. After dividing by mean distance, the Spearman
correlation is {f2(s['scale_free'])}.</p>
<figure>
<img src="{_img(os.path.join(outdir, 'h1_vs_corr.png'))}" alt="Scatter of H1 persistence against average correlation and distribution of loop counts">
<figcaption><span>Figure 2.</span> (a) Total {H1} persistence against average
correlation; each point is one Friday, with weeks inside the declines marked
separately. (b) Distribution of the number of {H1} bars per Friday.</figcaption>
</figure>

<h3>3.3 Timing around the declines</h3>
<div class="tblock">
<p class="tcap"><span>Table 2.</span> Behaviour of each measure around the four
declines. Weeks are counted from the S&amp;P 500 peak; negative values precede it.</p>
{table2}
<p class="tnote"><i>Note:</i> “First 2σ move” is the first week, between 26 weeks
before the peak and the trough, in which the measure's four-week mean lies at least
two standard deviations from its trailing 52-week mean in the stress direction
(correlation and absorption ratio up, {H1} persistence down). A dash means no such
week occurred. Four episodes cannot establish predictive power.</p>
</div>

<h2>4. Worked Example: Window Ending {info['end'].date()}</h2>
<p>The window runs from {info['start'].date()} to {info['end'].date()}. Average
correlation is {m['avg_corr']:.2f} and the absorption ratio is
{m['absorption']:.2f}. Pairs with correlation above 0.7 (edges present at
<i>d</i> ≈ 0.775) are: {edge_txt}. Components merge (finite {"H<sub>0</sub>"}
deaths) at <i>d</i> = {h0_txt}. {loop_sentence}</p>
<figure>
<img src="{_img(os.path.join(outdir, 'friday.png'))}" alt="Correlation heatmap and persistence diagram for the worked example">
<figcaption><span>Figure 3.</span> (a) Correlation matrix for the window ending
{info['end'].date()}. (b) Persistence diagram for the same window; a point's
vertical distance above the dashed diagonal is its lifetime.</figcaption>
</figure>
{table3}

</main></body></html>"""
    path = os.path.join(outdir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="closes CSV (index=date, columns=tickers)")
    ap.add_argument("--universe", choices=["sectors", "dow30"], default="sectors")
    ap.add_argument("--friday", default="2019-06-28", help="the Friday to inspect by hand")
    ap.add_argument("--author", default="Shrey Shah", help="name on the report")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--simulate", action="store_true", help="synthetic data (code test only)")
    ap.add_argument("--no-open", action="store_true", help="don't open the report in a browser")
    args = ap.parse_args()

    tickers = SECTORS if args.universe == "sectors" else DOW30
    tag = "SIMULATED" if args.simulate else args.universe
    outdir = f"out_{tag}"
    os.makedirs(outdir, exist_ok=True)
    default_csv = "sector_closes.csv" if args.universe == "sectors" else "dow30_closes.csv"

    circle_test()

    if args.simulate:
        closes = simulate_closes(tickers)
    elif args.csv:
        closes = load_closes(args.csv, tickers)
    elif os.path.exists(default_csv):
        closes = load_closes(default_csv, tickers)
    else:
        closes = download_closes(tickers, default_csv)
    if args.fetch_only:
        return

    rets = log_returns(closes)
    if args.universe == "sectors":
        rets = rets.dropna()
    print(f"Returns: {rets.shape[0]} days x {rets.shape[1]} assets, "
          f"{rets.index[0].date()} -> {rets.index[-1].date()}\n")

    print("=" * 70 + "\nStep 3: one Friday by hand\n" + "=" * 70)
    info = one_friday(rets, args.friday, outdir)

    print("\n" + "=" * 70 + "\nStep 4: every Friday\n" + "=" * 70)
    df = run_all_fridays(rets)
    df.to_csv(os.path.join(outdir, "weekly_measures.csv"))

    plot_timeline(df, os.path.join(outdir, "timeline.png"))
    plot_scatter(df, os.path.join(outdir, "h1_vs_corr.png"))
    plot_friday(info, os.path.join(outdir, "friday.png"))

    stats = compute_stats(df)
    text = summary_text(stats)
    print(text)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    stats["table"].to_csv(os.path.join(outdir, "decline_timing.csv"), index=False)

    report = write_report(stats, info, outdir, args.universe, args.simulate, args.author)
    from pathlib import Path
    uri = Path(report).resolve().as_uri()      # correct file:/// link on Windows and Mac
    print(f"\nReport saved to: {Path(report).resolve()}")
    print(f"Open it in a browser with: {uri}")
    print("To make a PDF: open it in Chrome, press Cmd/Ctrl+P, choose 'Save as PDF'.")
    if not args.no_open:
        import webbrowser
        if not webbrowser.open(uri):
            print("(Could not open a browser automatically; open the file above by hand.)")


if __name__ == "__main__":
    main()