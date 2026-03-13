"""
NYC Foster Care Forecasting
============================
Forecasts children in 24-hour foster care placements by NYC Community District
using annual ACS data (2020–2024).

Data: NYC Administration for Children's Services
      "Children in 24-hour Foster Care by Community District of Placement"

Models:
  - Linear Trend Regression
  - Exponential Smoothing
  - ARIMA
  - Ensemble (average)

Outputs:
  - forecast_foster_care.png  — dashboard with borough totals + top CDs
  - forecast_foster_care.csv  — 2025–2027 projections for every CD

Usage:
    python foster_care_forecast.py
    python foster_care_forecast.py --data-dir ./data --horizon 3 --output my_output.png
"""

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
#  Data loading
# ──────────────────────────────────────────────

BOROUGHS = {"BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"}
SKIP = ["TOTAL", "Unknown CD", "Outside of NYC", "NYC Total", "NaN",
        "Children in Foster", "Prepared", "Data Source", "Includes"]


def load_data(data_dir: str) -> pd.DataFrame:
    """Parse all yearly Excel files into a tidy long-format DataFrame."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("Children_In_24-hour_Foster_Care_by_CD_*.xlsx"))
    if not files:
        raise FileNotFoundError(
            f"No matching Excel files found in '{data_dir}'.\n"
            "Expected: Children_In_24-hour_Foster_Care_by_CD_<YEAR>.xlsx"
        )

    records = []
    for fpath in files:
        year_match = re.search(r"(\d{4})", fpath.stem.split("_")[-1])
        if not year_match:
            continue
        year = int(year_match.group(1))
        df = pd.read_excel(fpath, sheet_name=0, header=None)

        current_borough = None
        for _, row in df.iterrows():
            label = str(row[0]).strip()
            val = row[1]
            if label in BOROUGHS:
                current_borough = label
                continue
            if any(p in label for p in SKIP) or pd.isna(val):
                continue
            m = re.match(r"^([A-Z]{2,3}\d{2,3})\s+(.*)", label)
            if m and current_borough:
                records.append({
                    "year":    year,
                    "borough": current_borough,
                    "cd_code": m.group(1),
                    "cd_name": m.group(2).strip(),
                    "count":   int(val),
                })

    df_all = pd.DataFrame(records)
    print(f"Loaded {len(df_all)} records | "
          f"{df_all['cd_code'].nunique()} community districts | "
          f"years {df_all['year'].min()}–{df_all['year'].max()}")
    return df_all


# ──────────────────────────────────────────────
#  Forecasting models
# ──────────────────────────────────────────────

def linear_forecast(series: pd.Series, horizon: int) -> pd.Series:
    """OLS linear trend extrapolation."""
    x = np.arange(len(series)).reshape(-1, 1)
    lr = LinearRegression().fit(x, series.values)
    future_x = np.arange(len(series), len(series) + horizon).reshape(-1, 1)
    preds = lr.predict(future_x)
    preds = np.maximum(preds, 0)   # counts can't be negative
    future_years = [series.index[-1] + i + 1 for i in range(horizon)]
    return pd.Series(preds, index=future_years, name="Linear Trend")


def exp_smoothing_forecast(series: pd.Series, horizon: int) -> pd.Series:
    """Simple exponential smoothing."""
    model = SimpleExpSmoothing(series.values, initialization_method="estimated").fit()
    preds = np.maximum(model.forecast(horizon), 0)
    future_years = [series.index[-1] + i + 1 for i in range(horizon)]
    return pd.Series(preds, index=future_years, name="Exp Smoothing")


def arima_forecast(series: pd.Series, horizon: int) -> pd.Series:
    """ARIMA(1,1,0) — appropriate for short yearly series."""
    try:
        model = ARIMA(series.values, order=(1, 1, 0)).fit()
        preds = np.maximum(model.forecast(horizon), 0)
    except Exception:
        # Fallback: linear if ARIMA fails on very short series
        return linear_forecast(series, horizon).rename("ARIMA")
    future_years = [series.index[-1] + i + 1 for i in range(horizon)]
    return pd.Series(preds, index=future_years, name="ARIMA")


def ensemble_forecast(*forecasts: pd.Series) -> pd.Series:
    df = pd.concat(forecasts, axis=1)
    ens = df.mean(axis=1)
    ens.name = "Ensemble"
    return ens


def forecast_series(series: pd.Series, horizon: int) -> dict:
    lin = linear_forecast(series, horizon)
    exp = exp_smoothing_forecast(series, horizon)
    arm = arima_forecast(series, horizon)
    ens = ensemble_forecast(lin, exp, arm)
    return {"Linear Trend": lin, "Exp Smoothing": exp, "ARIMA": arm, "Ensemble": ens}


# ──────────────────────────────────────────────
#  Leave-one-out evaluation (use 2020-2023 → predict 2024)
# ──────────────────────────────────────────────

def evaluate_models(df: pd.DataFrame) -> pd.DataFrame:
    """Leave-last-year-out evaluation across all CDs."""
    rows = []
    for cd_code, grp in df.groupby("cd_code"):
        grp = grp.sort_values("year").set_index("year")["count"]
        if len(grp) < 4:
            continue
        train, actual = grp.iloc[:-1], grp.iloc[-1]
        forecasts = forecast_series(train, horizon=1)
        for name, fc in forecasts.items():
            rows.append({
                "model": name,
                "cd_code": cd_code,
                "actual": actual,
                "predicted": fc.iloc[0],
            })
    results = pd.DataFrame(rows)
    summary = (
        results.groupby("model")
        .apply(lambda g: pd.Series({
            "MAE":  round(mean_absolute_error(g["actual"], g["predicted"]), 1),
            "MAPE": round((abs(g["actual"] - g["predicted"]) / g["actual"]).mean() * 100, 1),
        }))
        .sort_values("MAE")
    )
    return summary


# ──────────────────────────────────────────────
#  Aggregate & forecast helpers
# ──────────────────────────────────────────────

def borough_totals(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["year", "borough"])["count"].sum().reset_index()


def top_cds(df: pd.DataFrame, n: int = 10) -> list:
    """Top N CDs by 2024 count."""
    latest = df[df["year"] == df["year"].max()]
    return latest.nlargest(n, "count")["cd_code"].tolist()


# ──────────────────────────────────────────────
#  Visualisation
# ──────────────────────────────────────────────

BOROUGH_COLORS = {
    "BRONX":         "#f72585",
    "BROOKLYN":      "#4cc9f0",
    "MANHATTAN":     "#ffd166",
    "QUEENS":        "#06d6a0",
    "STATEN ISLAND": "#a2d2ff",
}

MODEL_COLORS = {
    "Linear Trend": "#4cc9f0",
    "Exp Smoothing": "#f77f00",
    "ARIMA":         "#f72585",
    "Ensemble":      "#ffd166",
}


def plot_dashboard(df: pd.DataFrame, horizon: int, eval_summary: pd.DataFrame,
                   save_path: str = "forecast_foster_care.png"):
    fig = plt.figure(figsize=(20, 16), facecolor="#0f0f13")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)

    ax_bor  = fig.add_subplot(gs[0, :2])   # borough trends
    ax_nyc  = fig.add_subplot(gs[0, 2])    # NYC total
    ax_top1 = fig.add_subplot(gs[1, 0])    # top CD spotlight
    ax_top2 = fig.add_subplot(gs[1, 1])
    ax_top3 = fig.add_subplot(gs[1, 2])
    ax_bar  = fig.add_subplot(gs[2, 0])    # 2024 borough bar
    ax_tbl  = fig.add_subplot(gs[2, 1])    # eval table
    ax_chg  = fig.add_subplot(gs[2, 2])    # % change heatmap-bar

    def style(ax):
        ax.set_facecolor("#16161d")
        for sp in ax.spines.values():
            sp.set_edgecolor("#2e2e3a")
        ax.tick_params(colors="#9090aa", labelsize=7)
        ax.xaxis.label.set_color("#9090aa")
        ax.yaxis.label.set_color("#9090aa")

    for ax in [ax_bor, ax_nyc, ax_top1, ax_top2, ax_top3, ax_bar, ax_tbl, ax_chg]:
        style(ax)

    title_kw = dict(color="#e0e0f0", fontsize=9, fontweight="bold", pad=6)
    years_hist = sorted(df["year"].unique())

    # ── Borough trends ──
    bt = borough_totals(df)
    for borough, grp in bt.groupby("borough"):
        grp = grp.sort_values("year")
        c = BOROUGH_COLORS[borough]
        ax_bor.plot(grp["year"], grp["count"], color=c, lw=2, marker="o",
                    markersize=5, label=borough.title())
        # forecast borough total
        s = grp.set_index("year")["count"]
        fc = forecast_series(s, horizon)["Ensemble"]
        ax_bor.plot(fc.index, fc.values, color=c, lw=1.5, ls="--", alpha=0.7)
        ax_bor.axvline(s.index[-1] + 0.5, color="#ffffff", lw=0.5, ls=":", alpha=0.3)
    ax_bor.set_title("Foster Care Placements by Borough (solid=history, dashed=forecast)", **title_kw)
    ax_bor.legend(fontsize=7, facecolor="#1e1e28", edgecolor="#2e2e3a", labelcolor="#d0d0e8")
    ax_bor.set_ylabel("Children", color="#9090aa", fontsize=7)

    # ── NYC total + all model forecasts ──
    nyc = df.groupby("year")["count"].sum().sort_index()
    ax_nyc.plot(nyc.index, nyc.values, color="#e0e0f0", lw=2, marker="o", markersize=5, label="Actual")
    for mname, fc in forecast_series(nyc, horizon).items():
        c = MODEL_COLORS[mname]
        lw = 2.2 if mname == "Ensemble" else 1.2
        ls = "--" if mname == "Ensemble" else ":"
        ax_nyc.plot(fc.index, fc.values, color=c, lw=lw, ls=ls, label=mname)
    ax_nyc.axvline(nyc.index[-1] + 0.5, color="#ff6b6b", lw=0.8, ls="--", alpha=0.5)
    ax_nyc.set_title("NYC Citywide Total", **title_kw)
    ax_nyc.legend(fontsize=6, facecolor="#1e1e28", edgecolor="#2e2e3a", labelcolor="#d0d0e8")

    # ── Top 3 CD spotlights ──
    top3 = top_cds(df, n=3)
    for ax, cd_code in zip([ax_top1, ax_top2, ax_top3], top3):
        sub = df[df["cd_code"] == cd_code].sort_values("year")
        s = sub.set_index("year")["count"]
        cd_name = sub["cd_name"].iloc[0]
        borough = sub["borough"].iloc[0]
        c = BOROUGH_COLORS[borough]
        ax.plot(s.index, s.values, color=c, lw=2, marker="o", markersize=5)
        ens_fc = forecast_series(s, horizon)["Ensemble"]
        ax.plot(ens_fc.index, ens_fc.values, color=c, lw=1.8, ls="--", alpha=0.8)
        ax.fill_between(ens_fc.index, ens_fc.values * 0.9, ens_fc.values * 1.1,
                        color=c, alpha=0.12)
        ax.axvline(s.index[-1] + 0.5, color="#ff6b6b", lw=0.7, ls="--", alpha=0.4)
        ax.set_title(f"{cd_code} {cd_name[:22]}", **title_kw)
        ax.set_ylabel("Children", color="#9090aa", fontsize=7)

    # ── 2024 borough bar chart ──
    latest_bt = bt[bt["year"] == bt["year"].max()].sort_values("count", ascending=True)
    colors_bar = [BOROUGH_COLORS[b] for b in latest_bt["borough"]]
    ax_bar.barh(latest_bt["borough"].str.title(), latest_bt["count"],
                color=colors_bar, edgecolor="#2e2e3a", height=0.6)
    for _, row in latest_bt.iterrows():
        ax_bar.text(row["count"] + 20, list(latest_bt["borough"]).index(row["borough"]),
                    str(int(row["count"])), color="#e0e0f0", va="center", fontsize=7)
    ax_bar.set_title("2024 Placements by Borough", **title_kw)
    ax_bar.set_xlabel("Children", color="#9090aa", fontsize=7)

    # ── Evaluation table ──
    ax_tbl.axis("off")
    tbl_data = eval_summary.reset_index()
    tbl_data.columns = ["Model", "MAE", "MAPE %"]
    tbl = ax_tbl.table(
        cellText=tbl_data.values,
        colLabels=tbl_data.columns,
        cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor("#1e1e28" if r == 0 else "#16161d")
        cell.set_edgecolor("#2e2e3a")
        cell.set_text_props(color="#e0e0f0" if r == 0 else "#c0c0d8")
        if r == 1:   # best model row
            cell.set_facecolor("#1a2a1a")
    ax_tbl.set_title("Model Evaluation (predict 2024 from 2020–2023)", **title_kw)

    # ── % change 2020→2024 by CD (top movers) ──
    pct = (
        df.groupby(["cd_code", "year"])["count"].sum()
        .unstack("year")
        .assign(pct_change=lambda d: (d[2024] - d[2020]) / d[2020] * 100)
        .sort_values("pct_change")
    )
    n_show = 12
    pct_top = pd.concat([pct.head(n_show // 2), pct.tail(n_show // 2)])
    colors_chg = ["#f72585" if v < 0 else "#06d6a0" for v in pct_top["pct_change"]]
    ax_chg.barh(pct_top.index, pct_top["pct_change"], color=colors_chg,
                edgecolor="#2e2e3a", height=0.6)
    ax_chg.axvline(0, color="#e0e0f0", lw=0.8)
    ax_chg.set_title("% Change 2020→2024 (top movers)", **title_kw)
    ax_chg.set_xlabel("% Change", color="#9090aa", fontsize=7)

    fig.suptitle(
        "NYC Children in 24-Hour Foster Care — Historical Trends & Forecast\n"
        "Data: NYC Administration for Children's Services (ACS)",
        color="#e0e0f0", fontsize=13, fontweight="bold", y=0.995
    )
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Dashboard saved → {save_path}")
    plt.close()


# ──────────────────────────────────────────────
#  CSV export
# ──────────────────────────────────────────────

def export_forecasts(df: pd.DataFrame, horizon: int, save_path: str):
    rows = []
    for cd_code, grp in df.groupby("cd_code"):
        grp = grp.sort_values("year")
        meta = grp[["borough", "cd_name"]].iloc[-1]
        s = grp.set_index("year")["count"]
        forecasts = forecast_series(s, horizon)
        for fname, fc in forecasts.items():
            for yr, val in fc.items():
                rows.append({
                    "cd_code":  cd_code,
                    "cd_name":  meta["cd_name"],
                    "borough":  meta["borough"],
                    "year":     yr,
                    "model":    fname,
                    "forecast": round(val, 1),
                })
    out = pd.DataFrame(rows).sort_values(["borough", "cd_code", "year", "model"])
    out.to_csv(save_path, index=False)
    print(f"Forecast CSV saved → {save_path}")
    return out


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="NYC Foster Care Forecaster")
    p.add_argument("--data-dir", type=str, default=".",
                   help="Directory containing the yearly Excel files")
    p.add_argument("--horizon",  type=int, default=3,
                   help="Years to forecast ahead (default: 3 → 2025–2027)")
    p.add_argument("--output",   type=str, default="forecast_foster_care.png")
    return p.parse_args()


def main():
    args = parse_args()

    # Load
    df = load_data(args.data_dir)

    # Evaluate
    print("\nRunning leave-one-out model evaluation (train 2020–2023, predict 2024)...")
    eval_summary = evaluate_models(df)
    print("\nModel performance across all community districts:")
    print(eval_summary.to_string())

    # NYC summary
    nyc_by_year = df.groupby("year")["count"].sum()
    print("\nNYC citywide totals:")
    for yr, cnt in nyc_by_year.items():
        print(f"  {yr}: {cnt:,}")

    # Plot
    print("\nGenerating dashboard...")
    plot_dashboard(df, args.horizon, eval_summary, save_path=args.output)

    # Export CSV
    csv_path = args.output.replace(".png", ".csv")
    export_forecasts(df, args.horizon, csv_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
