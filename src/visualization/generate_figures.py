"""
generate_figures.py — README scientific figure generator for Solar-PCNN-Research.

Loads actual project data and experimental artifacts; writes all figures to
docs/figures/  without retraining any model.

Usage (from repo root, with project .venv active):
    python -m src.visualization.generate_figures

Each figure is saved as docs/figures/fig<NN>_<slug>.png at 300 DPI.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FIGS_SRC = ROOT / "data" / "figures"
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#1f77b4",
    "secondary": "#ff7f0e",
    "tertiary":  "#2ca02c",
    "quaternary":"#d62728",
    "quinary":   "#9467bd",
    "bg":        "#f8f9fa",
    "grid":      "#e0e0e0",
}
CMAP_DIV  = "RdBu_r"
CMAP_SEQ  = "YlOrRd"
DPI       = 300
FMT       = "png"

def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "axes.edgecolor":   "#333333",
        "axes.linewidth":   0.8,
        "axes.grid":        True,
        "grid.color":       PALETTE["grid"],
        "grid.linewidth":   0.5,
        "font.family":      "DejaVu Sans",
        "font.size":        9,
        "axes.titlesize":   10,
        "axes.labelsize":   9,
        "xtick.labelsize":  8,
        "ytick.labelsize":  8,
        "legend.fontsize":  8,
        "legend.framealpha":0.9,
        "lines.linewidth":  1.4,
        "figure.dpi":       DPI,
    })

_style()


def save(fig: plt.Figure, name: str) -> Path:
    p = OUT / f"{name}.{FMT}"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓  {p.name}")
    return p


def copy_existing(src: Path, dest_name: str) -> Path:
    """Copy an already-generated figure into docs/figures under a canonical name."""
    import shutil
    dest = OUT / f"{dest_name}.{FMT}"
    if src.exists():
        shutil.copy2(src, dest)
        print(f"  ✓  {dest.name}  (copied from {src.relative_to(ROOT)})")
    else:
        print(f"  ✗  MISSING source: {src}")
    return dest


# ── Data loaders ───────────────────────────────────────────────────────────────

def load_train_raw() -> pd.DataFrame:
    return pd.read_csv(PROC / "train_raw.csv", parse_dates=["timestamp"])


def load_test_raw() -> pd.DataFrame:
    return pd.read_csv(PROC / "test_raw.csv", parse_dates=["timestamp"])


def load_full_raw() -> pd.DataFrame:
    return pd.read_csv(PROC / "nsrdb_model_ready_raw.csv", parse_dates=["timestamp"])


def load_ninja() -> pd.DataFrame:
    return pd.read_csv(PROC / "ninja_2019_prepared.csv", parse_dates=["time"])


def load_phase2() -> dict:
    with open(PROC / "phase2_summary.json") as f:
        return json.load(f)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_npz(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def load_history(path: Path) -> pd.DataFrame:
    return pd.DataFrame(load_json(path))



# ══════════════════════════════════════════════════════════════════════════════
# FIG 01 — Dataset overview: GHI time-series + hourly target distribution
# ══════════════════════════════════════════════════════════════════════════════
def fig01_dataset_overview() -> None:
    df = load_full_raw()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)

    # Panel (a): monthly-mean GHI
    df["month"] = pd.to_datetime(df["timestamp"]).dt.to_period("M").astype(str)
    monthly = df.groupby("month")["GHI"].mean().reset_index()
    monthly["month_dt"] = pd.to_datetime(monthly["month"])
    monthly = monthly.sort_values("month_dt")
    axes[0].fill_between(range(len(monthly)), monthly["GHI"],
                         alpha=0.35, color=PALETTE["primary"])
    axes[0].plot(range(len(monthly)), monthly["GHI"],
                 color=PALETTE["primary"], linewidth=1.6)
    axes[0].set_xticks(range(0, len(monthly), 6))
    axes[0].set_xticklabels(monthly["month"].iloc[::6], rotation=30, ha="right")
    axes[0].set_ylabel("Monthly-Mean GHI (W/m²)")
    axes[0].set_xlabel("Month")
    axes[0].set_title("(a)  NSRDB Monthly-Mean Global Horizontal Irradiance — 2016–2020")

    # Panel (b): hourly target power distribution
    target = df["target_power"].dropna()
    target_nonzero = target[target > 0]
    axes[1].hist(target, bins=80, color=PALETTE["secondary"], alpha=0.7,
                 edgecolor="white", linewidth=0.3, label="All hours (incl. night)")
    axes[1].hist(target_nonzero, bins=60, color=PALETTE["primary"], alpha=0.6,
                 edgecolor="white", linewidth=0.3, label="Daytime only (> 0 W)")
    axes[1].axvline(target.mean(), color=PALETTE["quaternary"], linewidth=1.5,
                    linestyle="--", label=f"Mean = {target.mean():.1f} W")
    axes[1].set_xlabel("Target Power (W)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("(b)  Distribution of Physics-Derived Target Power (TS250 Panel, 250 W rated)")
    axes[1].legend()

    fig.suptitle("Figure 1.  NSRDB Dataset Overview — Irradiance Time-Series and Target Power Distribution",
                 fontsize=11, fontweight="bold")
    save(fig, "fig01_dataset_overview")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 02 — Feature correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
def fig02_correlation_heatmap() -> None:
    df = load_train_raw()
    FEAT = ["GHI","DNI","DHI","Temperature","Relative Humidity","Pressure",
            "Surface Albedo","Wind Speed","Wind Direction","Dew Point",
            "Precipitable Water","Solar Zenith Angle","hour_sin","hour_cos"]
    feat_cols = [c for c in FEAT if c in df.columns]
    corr = df[feat_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask)] = True

    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=CMAP_DIV,
                vmin=-1, vmax=1, center=0, ax=ax,
                annot_kws={"size": 7}, linewidths=0.4, linecolor="#cccccc",
                cbar_kws={"shrink": 0.7, "label": "Pearson r"})

    short = {"Relative Humidity":"RH","Surface Albedo":"Albedo",
             "Wind Speed":"WS","Wind Direction":"WD","Dew Point":"Dew Pt",
             "Precipitable Water":"Precip W","Solar Zenith Angle":"SZA"}
    labels = [short.get(c, c) for c in corr.columns]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, rotation=0, fontsize=8)
    ax.set_title("Figure 2.  Feature Correlation Matrix — Training Set (2016–Mar 2019)",
                 fontsize=11, fontweight="bold")
    save(fig, "fig02_correlation_heatmap")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 03 — Feature distribution panel (6 key variables)
# ══════════════════════════════════════════════════════════════════════════════
def fig03_feature_distributions() -> None:
    df = load_train_raw()
    features = [
        ("GHI",                "GHI (W/m²)",          PALETTE["primary"]),
        ("DNI",                "DNI (W/m²)",          PALETTE["secondary"]),
        ("DHI",                "DHI (W/m²)",          PALETTE["tertiary"]),
        ("Temperature",        "Temperature (°C)",    PALETTE["quaternary"]),
        ("Relative Humidity",  "Relative Humidity (%)",PALETTE["quinary"]),
        ("Solar Zenith Angle", "Solar Zenith Angle (°)","#8c564b"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, (col, label, color) in zip(axes.flatten(), features):
        vals = df[col].dropna()
        ax.hist(vals, bins=60, color=color, alpha=0.75,
                edgecolor="white", linewidth=0.3)
        ax2 = ax.twinx()
        vals.plot.kde(ax=ax2, color=color, linewidth=2.0, alpha=0.9)
        ax2.set_ylabel("Density", fontsize=7)
        ax2.tick_params(labelsize=7)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.set_title(col)

    fig.suptitle("Figure 3.  Distribution of Key Input Features — Training Split (28,062 samples)",
                 fontsize=11, fontweight="bold")
    save(fig, "fig03_feature_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 04 — Diurnal and seasonal irradiance profiles
# ══════════════════════════════════════════════════════════════════════════════
def fig04_diurnal_seasonal() -> None:
    df = load_full_raw()
    df["hour"]  = pd.to_datetime(df["timestamp"]).dt.hour
    df["month"] = pd.to_datetime(df["timestamp"]).dt.month

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    # Panel (a): diurnal by season
    seasons = {
        "Winter (Dec–Feb)": [12, 1, 2],
        "Spring (Mar–May)": [3, 4, 5],
        "Summer (Jun–Aug)": [6, 7, 8],
        "Autumn (Sep–Nov)": [9, 10, 11],
    }
    colors_s = [PALETTE["primary"], PALETTE["tertiary"],
                PALETTE["quaternary"], PALETTE["secondary"]]
    for (season, months), color in zip(seasons.items(), colors_s):
        sub = df[df["month"].isin(months)]
        hourly = sub.groupby("hour")["GHI"].mean()
        axes[0].plot(hourly.index, hourly.values, label=season, color=color, linewidth=2.0)
    axes[0].set_xlabel("Hour of Day (IST)")
    axes[0].set_ylabel("Mean GHI (W/m²)")
    axes[0].set_title("(a)  Diurnal GHI Profile by Season")
    axes[0].legend(fontsize=7)
    axes[0].set_xlim(0, 23)

    # Panel (b): monthly-mean power target
    monthly_power = df.groupby("month")["target_power"].mean()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    bars = axes[1].bar(monthly_power.index, monthly_power.values,
                       color=PALETTE["secondary"], alpha=0.75, edgecolor="white")
    axes[1].plot(monthly_power.index, monthly_power.values,
                 "o-", color=PALETTE["primary"], linewidth=2.0, markersize=5)
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xticklabels(month_names, rotation=30)
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Target Power (W)")
    axes[1].set_title("(b)  Monthly-Mean Physics-Derived Target Power")

    fig.suptitle("Figure 4.  Temporal Irradiance and Power Profiles — NSRDB 2016–2020",
                 fontsize=11, fontweight="bold")
    save(fig, "fig04_diurnal_seasonal")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 05 — Data preprocessing pipeline (conceptual diagram)
# ══════════════════════════════════════════════════════════════════════════════
def fig05_preprocessing_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")

    stages = [
        ("NSRDB\n2016–2020\n43,848 h", 1.0,  "#4e79a7"),
        ("Quality\nAssurance\n0 nulls / gaps", 3.0, "#f28e2b"),
        ("Feature\nEngineering\nhour_sin / cos", 5.0, "#59a14f"),
        ("Physics\nTarget\nP_bounded (W)", 7.0, "#e15759"),
        ("Chronological\nSplit\n28k / 7k / 8.8k", 9.0, "#76b7b2"),
        ("Z-score\nScaler\ntrain-only fit", 11.0, "#edc948"),
        ("Normalized\nArrays\nmodel input", 13.0, "#b07aa1"),
    ]

    for label, x, color in stages:
        box = mpatches.FancyBboxPatch((x - 0.85, 1.4), 1.7, 2.0,
            boxstyle="round,pad=0.08", linewidth=1.5,
            edgecolor="#333333", facecolor=color, alpha=0.88)
        ax.add_patch(box)
        ax.text(x, 2.42, label, ha="center", va="center",
                fontsize=8, color="white", fontweight="bold",
                multialignment="center", linespacing=1.4)

    for i in range(len(stages) - 1):
        x0 = stages[i][1] + 0.85
        x1 = stages[i + 1][1] - 0.85
        ax.annotate("", xy=(x1, 2.4), xytext=(x0, 2.4),
                    arrowprops=dict(arrowstyle="->", color="#444444",
                                   lw=1.6, mutation_scale=16))

    ax.text(7.0, 0.6,
            "Ninja 2019 (8,760 h, 10 kW system) → joined as external labels for multi-task training only",
            ha="center", va="center", fontsize=8, color="#555555",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff9e6",
                      edgecolor="#ccaa00", linewidth=1.0))

    ax.set_title("Figure 5.  Data Preprocessing Pipeline — NSRDB to Normalized Model Input",
                 fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig05_preprocessing_pipeline")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 06 — Dataset split summary (sizes + GHI mean per split)
# ══════════════════════════════════════════════════════════════════════════════
def fig06_data_splits() -> None:
    train = load_train_raw()
    val   = pd.read_csv(PROC / "val_raw.csv", parse_dates=["timestamp"])
    test  = load_test_raw()

    splits     = ["Train\n2016 – Mar 2019", "Validation\nMar – Dec 2019", "Test\n2020"]
    sizes      = [len(train), len(val), len(test)]
    ghi_means  = [train["GHI"].mean(), val["GHI"].mean(), test["GHI"].mean()]
    pwr_means  = [train["target_power"].mean(), val["target_power"].mean(), test["target_power"].mean()]
    colors_sp  = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"]]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), constrained_layout=True)

    # (a) sample counts
    bars = axes[0].bar(splits, sizes, color=colors_sp, alpha=0.8, edgecolor="white")
    for bar, n in zip(bars, sizes):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150,
                     f"{n:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_title("(a)  Chronological Split Sizes")
    axes[0].set_ylim(0, max(sizes) * 1.15)

    # (b) mean GHI per split
    bars2 = axes[1].bar(splits, ghi_means, color=colors_sp, alpha=0.8, edgecolor="white")
    for bar, v in zip(bars2, ghi_means):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 2,
                     f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Mean GHI (W/m²)")
    axes[1].set_title("(b)  Mean GHI per Split")
    axes[1].set_ylim(0, max(ghi_means) * 1.2)

    # (c) mean target power per split
    bars3 = axes[2].bar(splits, pwr_means, color=colors_sp, alpha=0.8, edgecolor="white")
    for bar, v in zip(bars3, pwr_means):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                     f"{v:.1f} W", ha="center", va="bottom", fontsize=9)
    axes[2].set_ylabel("Mean Target Power (W)")
    axes[2].set_title("(c)  Mean Target Power per Split")
    axes[2].set_ylim(0, max(pwr_means) * 1.2)

    fig.suptitle("Figure 6.  Chronological Train / Validation / Test Split Characteristics",
                 fontsize=11, fontweight="bold")
    save(fig, "fig06_data_splits")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 07 — Feature importance (AR-PCNN physics path, permutation MAE increase)
# ══════════════════════════════════════════════════════════════════════════════
def fig07_feature_importance() -> None:
    csv_path = ART / "phase9" / "csv" / "exp06_importance_physics_ar.csv"
    df = pd.read_csv(csv_path)
    df = df.sort_values("importance_mae_increase", ascending=True)

    SHORT = {
        "GHI": "GHI", "DNI": "DNI", "DHI": "DHI",
        "Temperature": "Temperature", "Relative Humidity": "RH",
        "Pressure": "Pressure", "Surface Albedo": "Albedo",
        "Wind Speed": "Wind Speed", "Wind Direction": "Wind Dir",
        "Dew Point": "Dew Point", "Precipitable Water": "Precip. Water",
        "Solar Zenith Angle": "Solar Zenith Angle",
        "hour_sin": "Hour sin", "hour_cos": "Hour cos",
    }
    df["short"] = df["feature"].map(lambda x: SHORT.get(x, x))
    colors = [PALETTE["quaternary"] if v < 0 else PALETTE["primary"]
              for v in df["importance_mae_increase"]]

    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    bars = ax.barh(df["short"], df["importance_mae_increase"],
                   color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Permutation MAE Increase (W) — AR-PCNN Physics Path")
    ax.set_title("Figure 7.  Feature Importance via Permutation on the AR-PCNN Physics Path\n"
                 "(Positive = feature removal hurts performance)",
                 fontsize=10, fontweight="bold")

    pos_patch = mpatches.Patch(color=PALETTE["primary"],  alpha=0.85, label="Positive contribution")
    neg_patch = mpatches.Patch(color=PALETTE["quaternary"], alpha=0.85, label="Slight negative")
    ax.legend(handles=[pos_patch, neg_patch], loc="lower right", fontsize=8)
    save(fig, "fig07_feature_importance")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 08 — Physics target derivation illustration (P_bounded equation)
# ══════════════════════════════════════════════════════════════════════════════
def fig08_physics_target() -> None:
    df = load_full_raw()
    ghi_sorted = df["GHI"].sort_values().values
    # Simplified physics prior: P ≈ η * A * GHI * (1 + γ*(T - T_ref)) clipped to [0, P_rated]
    eta = 0.154; A = 1.63; gamma = -0.004; T_ref = 25.0; P_rated = 250.0
    T_mean = df["Temperature"].mean()
    P_phys = np.clip(eta * A * ghi_sorted * (1 + gamma * (T_mean - T_ref)),
                     0, 1.1 * P_rated)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # (a) P_physics vs GHI scatter (sample 3000 pts for speed)
    idx = np.random.default_rng(42).choice(len(df), 3000, replace=False)
    axes[0].scatter(df["GHI"].iloc[idx], df["target_power"].iloc[idx],
                    alpha=0.25, s=6, color=PALETTE["primary"], rasterized=True)
    ghi_lin = np.linspace(0, df["GHI"].max(), 300)
    p_lin   = np.clip(eta * A * ghi_lin * (1 + gamma * (T_mean - T_ref)), 0, 1.1 * P_rated)
    axes[0].plot(ghi_lin, p_lin, color=PALETTE["quaternary"], linewidth=2.0,
                 label="Analytical physics prior")
    axes[0].axhline(P_rated, color=PALETTE["secondary"], linewidth=1.4,
                    linestyle="--", label=f"P_rated = {P_rated} W")
    axes[0].set_xlabel("GHI (W/m²)")
    axes[0].set_ylabel("Target Power (W)")
    axes[0].set_title("(a)  Physics-Derived Target vs. GHI")
    axes[0].legend(fontsize=8)

    # (b) residual = target - prior (shows near-zero structure)
    df_sub = df.iloc[idx].copy()
    ghi_sub = df_sub["GHI"].values
    prior_sub = np.clip(eta * A * ghi_sub * (1 + gamma * (T_mean - T_ref)),
                        0, 1.1 * P_rated)
    residual_sub = df_sub["target_power"].values - prior_sub
    axes[1].scatter(ghi_sub, residual_sub, alpha=0.2, s=5,
                    color=PALETTE["tertiary"], rasterized=True)
    axes[1].axhline(0, color=PALETTE["quaternary"], linewidth=1.5, linestyle="--")
    axes[1].set_xlabel("GHI (W/m²)")
    axes[1].set_ylabel("Residual: Target − Prior (W)")
    axes[1].set_title("(b)  Residual Between Target and Physics Prior")

    fig.suptitle("Figure 8.  Physics Target Derivation — Bounded Analytical Prior and Residual Structure",
                 fontsize=11, fontweight="bold")
    save(fig, "fig08_physics_target")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 09 — Model architecture comparison (parameter counts + depth)
# ══════════════════════════════════════════════════════════════════════════════
def fig09_model_params() -> None:
    models   = ["PCNN\n(Baseline)", "AR-PCNN\n(Phase 5)", "CD-Multitask\n(Phase 6)"]
    params   = [13282, 13794, 14339]
    inf_ms   = [0.00886, 0.00854, 0.01539]
    gpu_mb   = [8.774, 8.774, 8.774]

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), constrained_layout=True)
    colors3 = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"]]

    for ax, vals, ylabel, title, fmt in [
        (axes[0], params,  "Parameters",         "(a)  Trainable Parameters",    "{:,}"),
        (axes[1], inf_ms,  "Inference (ms/sample)","(b)  Inference Latency",      "{:.4f}"),
        (axes[2], gpu_mb,  "GPU Peak Memory (MB)","(c)  GPU Peak Memory",         "{:.2f}"),
    ]:
        bars = ax.bar(models, vals, color=colors3, alpha=0.82, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02, fmt.format(v),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.25)

    fig.suptitle("Figure 9.  Computational Complexity — Parameters, Inference Latency, GPU Memory",
                 fontsize=11, fontweight="bold")
    save(fig, "fig09_model_complexity")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 10 — Training history: PCNN vs AR-PCNN loss curves
# ══════════════════════════════════════════════════════════════════════════════
def fig10_training_curves() -> None:
    pcnn_hist  = load_history(ART / "metrics" / "train_history.json")
    arpc_hist  = load_history(ART / "metrics" / "ar_pcnn_train_history.json")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)

    # (a) PCNN train + val loss
    axes[0].semilogy(pcnn_hist["epoch"], pcnn_hist["train_loss"],
                     color=PALETTE["primary"], label="Train loss", linewidth=1.6)
    axes[0].semilogy(pcnn_hist["epoch"], pcnn_hist["val_loss"],
                     color=PALETTE["secondary"], label="Val loss", linewidth=1.6, linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_title("(a)  PCNN Training — MSE + Physics Penalties")
    axes[0].legend()

    # (b) AR-PCNN train + val loss
    axes[1].semilogy(arpc_hist["epoch"], arpc_hist["train_loss"],
                     color=PALETTE["tertiary"], label="Train loss", linewidth=1.6)
    axes[1].semilogy(arpc_hist["epoch"], arpc_hist["val_loss"],
                     color=PALETTE["quaternary"], label="Val loss", linewidth=1.6, linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (log scale)")
    axes[1].set_title("(b)  AR-PCNN Training — Adaptive Residual Loss")
    axes[1].legend()

    # (c) AR-PCNN mean gate α over training
    axes[2].plot(arpc_hist["epoch"], arpc_hist["val_mean_alpha"],
                 color=PALETTE["quinary"], linewidth=2.0, label="Val mean α")
    axes[2].plot(arpc_hist["epoch"], arpc_hist["train_mean_alpha"],
                 color=PALETTE["quinary"], linewidth=1.2, linestyle=":",
                 alpha=0.7, label="Train mean α")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Mean Gate α")
    axes[2].set_title("(c)  AR-PCNN Gate α Convergence")
    axes[2].set_ylim(0.7, 1.02)
    axes[2].legend()

    fig.suptitle("Figure 10.  Training Dynamics — Loss Convergence and Gate Evolution",
                 fontsize=11, fontweight="bold")
    save(fig, "fig10_training_curves")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 11 — Actual vs Predicted scatter (PCNN & AR-PCNN on NSRDB test)
# ══════════════════════════════════════════════════════════════════════════════
def fig11_actual_vs_predicted() -> None:
    pcnn_npz = load_npz(ART / "metrics" / "predictions_test.npz")
    arpc_npz = load_npz(ART / "metrics" / "ar_pcnn_predictions_test.npz")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    rng = np.random.default_rng(0)

    for ax, npz, title, color, r2 in [
        (axes[0], pcnn_npz, "PCNN (Baseline)",  PALETTE["primary"],   0.9976),
        (axes[1], arpc_npz, "AR-PCNN (Phase 5)", PALETTE["tertiary"],  1.0000),
    ]:
        yt = npz["y_true"]; yp = npz["y_pred"]
        idx = rng.choice(len(yt), min(3000, len(yt)), replace=False)
        ax.scatter(yt[idx], yp[idx], alpha=0.3, s=5, color=color, rasterized=True)
        lim = max(yt.max(), yp.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Perfect fit")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("Observed Power (W)")
        ax.set_ylabel("Predicted Power (W)")
        ax.set_title(f"{title}\n(NSRDB Test  |  R² = {r2:.4f})")
        ax.legend(fontsize=8)

        # error band annotation
        mae = float(np.mean(np.abs(yt - yp)))
        ax.text(0.03, 0.96, f"MAE = {mae:.2e} W",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffcc",
                          edgecolor="#aaaaaa", alpha=0.9))

    fig.suptitle("Figure 11.  Actual vs. Predicted Solar Power — NSRDB Test Set",
                 fontsize=11, fontweight="bold")
    save(fig, "fig11_actual_vs_predicted")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 12 — Prediction error distribution (PCNN vs AR-PCNN)
# ══════════════════════════════════════════════════════════════════════════════
def fig12_error_distribution() -> None:
    pcnn_npz = load_npz(ART / "metrics" / "predictions_test.npz")
    arpc_npz = load_npz(ART / "metrics" / "ar_pcnn_predictions_test.npz")

    err_pcnn = pcnn_npz["y_pred"] - pcnn_npz["y_true"]
    err_arpc = arpc_npz["y_pred"] - arpc_npz["y_true"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax, err, label, color in [
        (axes[0], err_pcnn, "PCNN", PALETTE["primary"]),
        (axes[1], err_arpc, "AR-PCNN", PALETTE["tertiary"]),
    ]:
        ax.hist(err, bins=80, color=color, alpha=0.72, edgecolor="white", linewidth=0.3,
                density=True)
        ax.axvline(0,              color="#333333",           linewidth=1.4, linestyle="--")
        ax.axvline(err.mean(),     color=PALETTE["quaternary"], linewidth=1.4,
                   label=f"Mean = {err.mean():.3e} W")
        ax.axvline( np.std(err),   color=PALETTE["secondary"],  linewidth=1.0,
                   linestyle=":", label=f"±σ = {np.std(err):.3e} W")
        ax.axvline(-np.std(err),   color=PALETTE["secondary"],  linewidth=1.0, linestyle=":")
        ax.set_xlabel("Prediction Error (W)")
        ax.set_ylabel("Density")
        ax.set_title(f"{label} — Error Distribution (NSRDB Test Set)")
        ax.legend(fontsize=8)

    fig.suptitle("Figure 12.  Prediction Error Distributions — PCNN vs. AR-PCNN",
                 fontsize=11, fontweight="bold")
    save(fig, "fig12_error_distribution")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 13 — Residual analysis: residual vs predicted (AR-PCNN)
# ══════════════════════════════════════════════════════════════════════════════
def fig13_residual_analysis() -> None:
    arpc_npz = load_npz(ART / "metrics" / "ar_pcnn_predictions_test.npz")
    rng = np.random.default_rng(1)
    yt = arpc_npz["y_true"]; yp = arpc_npz["y_pred"]
    residual = yt - yp
    idx = rng.choice(len(yt), min(3000, len(yt)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # (a) residual vs predicted
    axes[0].scatter(yp[idx], residual[idx], alpha=0.3, s=5,
                    color=PALETTE["tertiary"], rasterized=True)
    axes[0].axhline(0, color="#333333", linewidth=1.2, linestyle="--")
    axes[0].set_xlabel("Predicted Power (W)")
    axes[0].set_ylabel("Residual (Observed − Predicted) (W)")
    axes[0].set_title("(a)  Residuals vs. Fitted Values — AR-PCNN")

    # (b) Q–Q-style: sorted residuals vs normal quantiles
    from scipy import stats as sp_stats
    qq_x = sp_stats.norm.ppf(np.linspace(0.01, 0.99, min(len(residual), 5000)))
    sorted_res = np.sort(residual)[:len(qq_x)]
    axes[1].plot(qq_x, sorted_res, ".", alpha=0.4, markersize=3,
                 color=PALETTE["primary"], rasterized=True)
    ql = min(qq_x.min(), sorted_res.min()); qu = max(qq_x.max(), sorted_res.max())
    axes[1].plot([ql, qu], [ql * residual.std(), qu * residual.std()],
                 color=PALETTE["quaternary"], linewidth=1.5,
                 linestyle="--", label="Normal reference")
    axes[1].set_xlabel("Theoretical Normal Quantile")
    axes[1].set_ylabel("Sample Residual Quantile (W)")
    axes[1].set_title("(b)  Q–Q Plot of Residuals — AR-PCNN")
    axes[1].legend(fontsize=8)

    fig.suptitle("Figure 13.  Residual Analysis — AR-PCNN NSRDB Test Set",
                 fontsize=11, fontweight="bold")
    save(fig, "fig13_residual_analysis")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 14 — Model comparison bar charts (MAE, RMSE, R² across all 5 models)
# ══════════════════════════════════════════════════════════════════════════════
def fig14_model_comparison() -> None:
    p7 = load_json(ART / "metrics" / "phase7_report.json")["ablation_metrics"]
    models_long = ["A: PCNN", "B: Residual\nOnly", "C: AR-PCNN", "D: AR-PCNN\n+Conf UQ", "E: CD\nMultitask"]
    keys_model  = ["A_pcnn","B_residual_only","C_residual_gate","D_residual_gate_uq","E_multitask"]
    colors5 = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"],
               PALETTE["quaternary"], PALETTE["quinary"]]

    nsrdb_mae   = [p7[k]["mae"]          for k in keys_model]
    nsrdb_rmse  = [p7[k]["rmse"]         for k in keys_model]
    ninja_r2    = [p7[k]["ninja_r2"]     for k in keys_model]
    picp        = [p7[k]["picp_calibrated"] if "picp_calibrated" in p7[k]
                   else p7[k].get("picp", 0.0) for k in keys_model]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    def _bar(ax, vals, ylabel, title, logy=False):
        bars = ax.bar(models_long, vals, color=colors5, alpha=0.82, edgecolor="white", width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * (1.08 if not logy else 2.0),
                    f"{v:.3e}" if abs(v) < 0.01 else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")

    _bar(axes[0, 0], nsrdb_mae,  "MAE (W)",             "(a)  NSRDB MAE — Physics Fidelity", logy=True)
    _bar(axes[0, 1], nsrdb_rmse, "RMSE (W)",            "(b)  NSRDB RMSE — Physics Fidelity", logy=True)
    _bar(axes[1, 0], ninja_r2,   "Ninja R² (—)",        "(c)  Cross-Domain R² (Renewables.ninja)")
    _bar(axes[1, 1], picp,       "Calibrated PICP (—)", "(d)  Calibrated PICP (target ≈ 0.95)")

    # Reference line for PICP target
    axes[1, 1].axhline(0.95, color="#333333", linewidth=1.2,
                       linestyle="--", label="Target PICP = 0.95")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Figure 14.  Ablation Study — Comparative Evaluation Across All Five Models",
                 fontsize=11, fontweight="bold")
    save(fig, "fig14_model_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 15 — Cross-domain comparison: 4 models on Renewables.ninja
# ══════════════════════════════════════════════════════════════════════════════
def fig15_cross_domain_comparison() -> None:
    ph6 = load_json(ART / "metrics" / "phase6_comparison.json")["ninja_full_2019"]
    keys  = ["pcnn", "ar_pcnn", "ar_pcnn_cd_multitask_external", "ar_pcnn_cd_finetune_external"]
    names = ["PCNN\n(A)", "AR-PCNN\n(C)", "CD-Multitask\n(E)", "CD-Finetune\n(failed)"]
    colors4 = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"], PALETTE["quaternary"]]

    r2s   = [ph6[k]["r2"]  for k in keys]
    maes  = [ph6[k]["mae"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

    # R²
    bars = axes[0].bar(names, r2s, color=colors4, alpha=0.85, edgecolor="white", width=0.5)
    for bar, v in zip(bars, r2s):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     (bar.get_height() if v >= 0 else 0) + 0.02,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("R² (—)")
    axes[0].set_title("(a)  Renewables.ninja R² — All Four Models")
    axes[0].set_ylim(-0.7, 1.05)
    axes[0].set_yticks([-0.5, 0, 0.25, 0.5, 0.75, 0.86, 1.0])

    # MAE
    bars2 = axes[1].bar(names, maes, color=colors4, alpha=0.85, edgecolor="white", width=0.5)
    for bar, v in zip(bars2, maes):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.01,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_ylabel("MAE (kW)")
    axes[1].set_title("(b)  Renewables.ninja MAE (kW) — 10 kW System")

    fig.suptitle("Figure 15.  Cross-Domain Transfer Performance — Renewables.ninja Full 2019",
                 fontsize=11, fontweight="bold")
    save(fig, "fig15_cross_domain_comparison")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 16 — λ_external sensitivity (Phase 9 Exp1)
# ══════════════════════════════════════════════════════════════════════════════
def fig16_lambda_sensitivity() -> None:
    df = pd.read_csv(ART / "phase9" / "csv" / "exp01_lambda_sensitivity.csv")
    # λ=0 is untrained-head control — keep but mark it
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    colors_lam = [PALETTE["quaternary"] if lam == 0.0 else PALETTE["primary"]
                  for lam in df["lambda_external"]]

    axes[0].plot(df["lambda_external"], df["ninja_r2"], "o-",
                 color=PALETTE["primary"], linewidth=2.0, markersize=7, zorder=3)
    axes[0].scatter(df["lambda_external"], df["ninja_r2"], c=colors_lam, s=60, zorder=4)
    axes[0].axhline(0, color="#aaaaaa", linewidth=0.8, linestyle=":")
    axes[0].scatter([0.0], [df[df["lambda_external"] == 0]["ninja_r2"].values[0]],
                    color=PALETTE["quaternary"], s=100, zorder=5,
                    label="λ=0 control (untrained head)")
    axes[0].set_xlabel("λ_external")
    axes[0].set_ylabel("Ninja R² (—)")
    axes[0].set_title("(a)  Renewables.ninja R² vs. λ_external")
    axes[0].legend(fontsize=8)

    axes[1].plot(df["lambda_external"], df["picp"], "s--",
                 color=PALETTE["secondary"], linewidth=2.0, markersize=7)
    axes[1].axhline(0.95, color=PALETTE["tertiary"], linewidth=1.4,
                    linestyle="--", label="Target PICP = 0.95")
    axes[1].set_xlabel("λ_external")
    axes[1].set_ylabel("Calibrated PICP (—)")
    axes[1].set_title("(b)  PICP vs. λ_external")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0.6, 1.02)

    fig.suptitle("Figure 16.  λ_external Sensitivity — Ninja R² and PICP vs. Loss Weight",
                 fontsize=11, fontweight="bold")
    save(fig, "fig16_lambda_sensitivity")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 17 — Multi-seed stability (Phase 9 Exp4)
# ══════════════════════════════════════════════════════════════════════════════
def fig17_multi_seed() -> None:
    df = pd.read_csv(ART / "phase9" / "csv" / "exp04_multi_seed_runs.csv")
    seeds = df["seed"].astype(str).tolist()
    ninja_r2 = df["ninja_r2"].values
    mean_r2  = ninja_r2.mean()
    std_r2   = ninja_r2.std()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # (a) per-seed bars
    bar_colors = [PALETTE["secondary"] if abs(v - mean_r2) < std_r2
                  else PALETTE["quaternary"] for v in ninja_r2]
    bars = axes[0].bar(seeds, ninja_r2, color=bar_colors, alpha=0.85,
                       edgecolor="white", width=0.55)
    axes[0].axhline(mean_r2, color=PALETTE["primary"], linewidth=2.0,
                    linestyle="--", label=f"Mean = {mean_r2:.4f}")
    axes[0].fill_between([-0.5, len(seeds) - 0.5],
                         mean_r2 - std_r2, mean_r2 + std_r2,
                         alpha=0.15, color=PALETTE["primary"],
                         label=f"±1σ = {std_r2:.4f}")
    for bar, v in zip(bars, ninja_r2):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xlabel("Random Seed")
    axes[0].set_ylabel("Renewables.ninja R²")
    axes[0].set_title("(a)  Per-Seed Ninja R² at λ_ext = 1.0")
    axes[0].set_ylim(0.84, 0.92)
    axes[0].legend(fontsize=8)

    # (b) box + strip
    axes[1].boxplot(ninja_r2, widths=0.4, patch_artist=True,
                    boxprops=dict(facecolor=PALETTE["primary"], alpha=0.4),
                    medianprops=dict(color=PALETTE["quaternary"], linewidth=2.0))
    for i, v in enumerate(ninja_r2):
        axes[1].scatter(1, v, s=60, zorder=5, color=PALETTE["secondary"],
                        edgecolors="#333", linewidths=0.5)
    axes[1].set_xticks([1])
    axes[1].set_xticklabels(["CD-Multitask\nλ=1.0"])
    axes[1].set_ylabel("Ninja R²")
    axes[1].set_title(f"(b)  Distribution  |  μ={mean_r2:.4f} ± {std_r2:.4f}")
    axes[1].set_ylim(0.84, 0.92)

    fig.suptitle("Figure 17.  Multi-Seed Stability — 5 Independent Runs at λ_ext = 1.0",
                 fontsize=11, fontweight="bold")
    save(fig, "fig17_multi_seed_stability")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 18 — Gate α interpretability: day vs night histogram
# ══════════════════════════════════════════════════════════════════════════════
def fig18_gate_interpretability() -> None:
    arpc_npz = load_npz(ART / "metrics" / "ar_pcnn_predictions_test.npz")
    alpha     = arpc_npz["alpha"].flatten()
    # Load test timestamps to split day/night
    test_df   = load_test_raw()
    hour_col  = pd.to_datetime(test_df["timestamp"]).dt.hour
    is_day    = ((hour_col >= 6) & (hour_col <= 18)).values

    alpha_day   = alpha[is_day[:len(alpha)]]
    alpha_night = alpha[~is_day[:len(alpha)]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # (a) histogram by day/night
    axes[0].hist(alpha_day,   bins=50, color=PALETTE["secondary"], alpha=0.7,
                 label=f"Daytime (n={len(alpha_day):,})", density=True,
                 edgecolor="white", linewidth=0.3)
    axes[0].hist(alpha_night, bins=50, color=PALETTE["primary"],   alpha=0.6,
                 label=f"Night-time (n={len(alpha_night):,})", density=True,
                 edgecolor="white", linewidth=0.3)
    axes[0].axvline(alpha_day.mean(),   color=PALETTE["secondary"], linewidth=1.5,
                    linestyle="--", label=f"Day mean = {alpha_day.mean():.4f}")
    axes[0].axvline(alpha_night.mean(), color=PALETTE["primary"],   linewidth=1.5,
                    linestyle="--", label=f"Night mean = {alpha_night.mean():.4f}")
    axes[0].set_xlabel("Gate α")
    axes[0].set_ylabel("Density")
    axes[0].set_title("(a)  Gate α Distribution — Day vs. Night (AR-PCNN)")
    axes[0].legend(fontsize=8)

    # (b) α vs hour of day
    if "y_true" in arpc_npz:
        hour_vals = hour_col.values[:len(alpha)]
        df_plot = pd.DataFrame({"hour": hour_vals, "alpha": alpha})
        hourly_alpha = df_plot.groupby("hour")["alpha"].mean()
        hourly_std   = df_plot.groupby("hour")["alpha"].std()
        axes[1].plot(hourly_alpha.index, hourly_alpha.values,
                     "o-", color=PALETTE["quinary"], linewidth=2.0, markersize=5)
        axes[1].fill_between(hourly_alpha.index,
                             hourly_alpha - hourly_std,
                             hourly_alpha + hourly_std,
                             alpha=0.2, color=PALETTE["quinary"])
        axes[1].set_xlabel("Hour of Day (IST)")
        axes[1].set_ylabel("Mean Gate α")
        axes[1].set_title("(b)  Diurnal Pattern of Gate α")
        axes[1].set_xlim(0, 23)
        axes[1].set_ylim(0.7, 1.05)

    fig.suptitle("Figure 18.  Adaptive Gate α — Physics Trust Factor by Time of Day (AR-PCNN)",
                 fontsize=11, fontweight="bold")
    save(fig, "fig18_gate_interpretability")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 19 — Uncertainty quantification: calibrated intervals (AR-PCNN)
# ══════════════════════════════════════════════════════════════════════════════
def fig19_uncertainty() -> None:
    uq_npz = load_npz(ART / "metrics" / "ar_pcnn_uncertainty_test.npz")
    rng = np.random.default_rng(42)

    # Sample 300 consecutive daylight points for clarity
    y_true = uq_npz["y_true"]
    lower  = uq_npz.get("lower_cal", uq_npz.get("lower", None))
    upper  = uq_npz.get("upper_cal", uq_npz.get("upper", None))
    mean_p = uq_npz.get("mean",  None)
    if mean_p is None:
        mean_p = (lower + upper) / 2 if lower is not None else y_true

    # pick 300-sample window in mid-dataset
    start = len(y_true) // 3
    n_show = min(300, len(y_true) - start)
    t = np.arange(n_show)
    yt  = y_true[start:start + n_show]
    mp  = mean_p[start:start + n_show]
    lo  = lower[start:start + n_show]  if lower is not None else mp - 5
    hi  = upper[start:start + n_show]  if upper is not None else mp + 5

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)

    # (a) time-series with intervals
    axes[0].fill_between(t, lo, hi, alpha=0.25, color=PALETTE["secondary"],
                         label="95% prediction interval")
    axes[0].plot(t, yt, "k-", linewidth=0.9, alpha=0.8, label="Observed", zorder=3)
    axes[0].plot(t, mp, color=PALETTE["primary"], linewidth=1.4, label="Predicted mean", zorder=4)
    axes[0].set_xlabel("Test-Set Sample Index")
    axes[0].set_ylabel("Power (W)")
    axes[0].set_title("(a)  AR-PCNN Calibrated Prediction Intervals (Conformal MC Dropout)")
    axes[0].legend(fontsize=8)

    # (b) coverage scatter: inside vs outside interval
    inside = (y_true >= lower) & (y_true <= upper) if lower is not None else np.ones(len(y_true), bool)
    picp_actual = inside.mean()
    out_idx = ~inside
    rng_idx = rng.choice(np.where(inside)[0],
                         min(500, inside.sum()), replace=False)
    axes[1].scatter(mean_p[rng_idx], y_true[rng_idx],
                    alpha=0.25, s=5, color=PALETTE["tertiary"],
                    rasterized=True, label="Inside interval")
    if out_idx.any():
        axes[1].scatter(mean_p[out_idx], y_true[out_idx],
                        alpha=0.6, s=8, color=PALETTE["quaternary"],
                        rasterized=True, label="Outside interval")
    lim = max(mean_p.max(), y_true.max()) * 1.05
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=1.2)
    axes[1].set_xlabel("Predicted Mean (W)")
    axes[1].set_ylabel("Observed (W)")
    axes[1].set_title(f"(b)  Interval Coverage  |  PICP = {picp_actual:.4f}")
    axes[1].legend(fontsize=8)

    fig.suptitle("Figure 19.  Uncertainty Quantification — Conformal-Calibrated MC Dropout Intervals",
                 fontsize=11, fontweight="bold")
    save(fig, "fig19_uncertainty_quantification")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 20 — Regime-wise error analysis (Phase 9 Exp8)
# ══════════════════════════════════════════════════════════════════════════════
def fig20_regime_errors() -> None:
    df = pd.read_csv(ART / "phase9" / "csv" / "exp08_regime_errors.csv")
    # Keep time-of-day regimes only
    tod = df[df["regime"].isin(["morning","afternoon","evening","night"])]
    # and GHI regimes
    ghi_reg = df[df["regime"].isin(["low_ghi","medium_ghi","high_ghi"])]

    models_map = {"PCNN": PALETTE["primary"],
                  "AR-PCNN": PALETTE["tertiary"],
                  "CD-Multitask": PALETTE["secondary"]}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    for ax, sub, title, xlabel in [
        (axes[0], tod,     "(a)  MAE by Time of Day",  "Time of Day Regime"),
        (axes[1], ghi_reg, "(b)  MAE by GHI Level",    "Irradiance Regime"),
    ]:
        regimes = sub["regime"].unique()
        x = np.arange(len(regimes))
        w = 0.25
        for i, (mname, color) in enumerate(models_map.items()):
            vals = [sub[(sub["regime"] == r) & (sub["model"] == mname)]["mae"].values
                    for r in regimes]
            vals = [v[0] if len(v) > 0 else 0.0 for v in vals]
            ax.bar(x + (i - 1) * w, vals, w, label=mname, color=color,
                   alpha=0.82, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=20, ha="right")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("MAE (W)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.set_yscale("log")

    fig.suptitle("Figure 20.  Regime-Wise Prediction Error — Time of Day and GHI Level",
                 fontsize=11, fontweight="bold")
    save(fig, "fig20_regime_errors")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 21 — Noise robustness (Phase 9 Exp9)
# ══════════════════════════════════════════════════════════════════════════════
def fig21_noise_robustness() -> None:
    csv = ART / "phase9" / "csv" / "exp09_noise_robustness.csv"
    if not csv.exists():
        print("  ⚠  exp09 CSV missing — skipping fig21")
        return
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    model_col = "model" if "model" in df.columns else df.columns[0]
    noise_col = [c for c in df.columns if "noise" in c.lower() or "sigma" in c.lower()][0]
    metric_col = [c for c in df.columns if "r2" in c.lower() or "rmse" in c.lower()][0]

    for model, grp in df.groupby(model_col):
        color = {"PCNN": PALETTE["primary"], "AR-PCNN": PALETTE["tertiary"],
                 "CD-Multitask": PALETTE["secondary"]}.get(model, PALETTE["quinary"])
        ax.plot(grp[noise_col], grp[metric_col], "o-", label=model, color=color, linewidth=2.0)

    ax.set_xlabel("Input Noise Level (σ)")
    ax.set_ylabel(metric_col.upper())
    ax.set_title("Figure 21.  Input Noise Robustness — R² Degradation Under Gaussian Perturbation",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    save(fig, "fig21_noise_robustness")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 22 — PCA embedding (before / after multitask — Phase 9 Exp7)
# ══════════════════════════════════════════════════════════════════════════════
def fig22_pca_embeddings() -> None:
    csv_before = ART / "phase9" / "csv" / "exp07_pca_before_multitask_AR.csv"
    csv_after  = ART / "phase9" / "csv" / "exp07_pca_after_multitask_CD.csv"
    if not csv_before.exists() or not csv_after.exists():
        print("  ⚠  PCA CSVs missing — skipping fig22")
        return

    df_b = pd.read_csv(csv_before)
    df_a = pd.read_csv(csv_after)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    rng = np.random.default_rng(99)

    for ax, df, title in [
        (axes[0], df_b, "(a)  Latent Space — AR-PCNN (Before Multitask)"),
        (axes[1], df_a, "(b)  Latent Space — CD-Multitask (After Multitask)"),
    ]:
        pc1 = df.iloc[:, 0].values; pc2 = df.iloc[:, 1].values
        # colour by power if column exists, else by index
        color_col = df.columns[2] if len(df.columns) > 2 else None
        raw_c = df[color_col].values if color_col else np.arange(len(df))
        # Encode strings to numeric codes for colouring
        if raw_c.dtype.kind in ("U", "O"):
            uniq = {v: i for i, v in enumerate(np.unique(raw_c))}
            c = np.array([uniq[v] for v in raw_c], dtype=float)
        else:
            c = raw_c.astype(float)
        idx = rng.choice(len(df), min(2000, len(df)), replace=False)
        sc = ax.scatter(pc1[idx], pc2[idx], c=c[idx], alpha=0.4, s=5,
                        cmap=CMAP_SEQ, rasterized=True)
        plt.colorbar(sc, ax=ax, label=color_col or "index", shrink=0.8)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)

    fig.suptitle("Figure 22.  Latent-Space PCA — Encoder Representations Before and After Multitask",
                 fontsize=11, fontweight="bold")
    save(fig, "fig22_pca_embeddings")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 23 — Metrics radar chart (5-model holistic comparison)
# ══════════════════════════════════════════════════════════════════════════════
def fig23_radar_chart() -> None:
    p7  = load_json(ART / "metrics" / "phase7_report.json")["ablation_metrics"]
    keys_model  = ["A_pcnn","B_residual_only","C_residual_gate","D_residual_gate_uq","E_multitask"]
    model_labels = ["A: PCNN","B: Residual\nOnly","C: AR-PCNN","D: AR-PCNN\n+UQ","E: CD\nMultitask"]

    # Normalize metrics to [0,1] for radar (higher = better for all)
    # We use: Ninja R², PICP_cal, 1-nMAE_nsrdb (normalised), feasible, physics_consistency
    ninja_r2  = np.array([p7[k]["ninja_r2"] for k in keys_model])
    # clip negative
    ninja_r2n = np.clip(ninja_r2, 0, 1)
    picp_cal  = np.array([p7[k].get("picp_calibrated", p7[k].get("picp", 0.5))
                          for k in keys_model])
    feasible  = np.array([p7[k]["feasible_fraction"] for k in keys_model])
    phys      = np.array([p7[k]["physics_consistency_score"] for k in keys_model])
    # inverted-MAE (normalise by PCNN MAE so higher = better)
    mae_arr   = np.array([p7[k]["mae"] for k in keys_model])
    inv_mae   = 1.0 - mae_arr / (mae_arr.max() + 1e-10)

    categories = ["Ninja R²", "PICP\n(calibrated)", "Feasibility", "Physics\nConsistency", "Inv-MAE\n(NSRDB)"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors5 = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"],
               PALETTE["quaternary"], PALETTE["quinary"]]

    for idx, (mname, color) in enumerate(zip(model_labels, colors5)):
        vals = [ninja_r2n[idx], picp_cal[idx], feasible[idx], phys[idx], inv_mae[idx]]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2.0, color=color, label=mname.replace("\n", " "))
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7)
    ax.set_title("Figure 23.  Holistic Radar Comparison — All Five Ablation Models",
                 fontsize=11, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    save(fig, "fig23_radar_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 24 — Physics loss decomposition (conceptual bar from loss.py params)
# ══════════════════════════════════════════════════════════════════════════════
def fig24_loss_decomposition() -> None:
    # Use actual JSON history to show loss components qualitatively
    hist = load_history(ART / "metrics" / "ar_pcnn_train_history.json")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    axes[0].semilogy(hist["epoch"], hist["val_loss"],
                     color=PALETTE["primary"], linewidth=2.0, label="AR-PCNN val loss")
    axes[0].semilogy(hist["epoch"], hist["val_mae"],
                     color=PALETTE["secondary"], linewidth=1.6,
                     linestyle="--", label="Val MAE (W)")
    axes[0].semilogy(hist["epoch"], hist["val_rmse"],
                     color=PALETTE["tertiary"], linewidth=1.6,
                     linestyle=":", label="Val RMSE (W)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Value (log scale)")
    axes[0].set_title("(a)  AR-PCNN Validation Metrics per Epoch")
    axes[0].legend(fontsize=8)

    # (b) conceptual physics constraint weight diagram
    ax2 = axes[1]
    ax2.axis("off")
    rows = [
        ("Component",          "Weight", "Formula"),
        ("MSE Loss",           "1.0",    "mean((ŷ − y)²)"),
        ("Capacity Penalty",   "λ₁ = 0.5", "mean(max(0, ŷ − 1.1·P_rated)²)"),
        ("Non-negativity Pen.", "λ₂ = 0.5", "mean(max(0, −ŷ)²)"),
        ("External Loss (CD)", "λ_ext",  "masked MSE on Ninja kW labels"),
        ("Total",              "—",      "L_MSE + λ₁·L_cap + λ₂·L_neg + λ_ext·L_ext"),
    ]
    table = ax2.table(cellText=rows[1:], colLabels=rows[0],
                      cellLoc="left", loc="center",
                      bbox=[0.0, 0.1, 1.0, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c5f8a")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef4fa")
        cell.set_edgecolor("#cccccc")
    ax2.set_title("(b)  Physics-Constrained Loss Decomposition", fontsize=10)

    fig.suptitle("Figure 24.  Training Loss — Validation Dynamics and Physics Constraint Components",
                 fontsize=11, fontweight="bold")
    save(fig, "fig24_loss_decomposition")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 25 — Comprehensive metrics table figure (publication-ready)
# ══════════════════════════════════════════════════════════════════════════════
def fig25_metrics_table() -> None:
    p7 = load_json(ART / "metrics" / "phase7_report.json")["ablation_metrics"]
    keys  = ["A_pcnn","B_residual_only","C_residual_gate","D_residual_gate_uq","E_multitask"]
    names = ["A: PCNN","B: Residual Only","C: AR-PCNN","D: AR-PCNN+UQ","E: CD-Multitask"]

    rows = []
    for k, n in zip(keys, names):
        m = p7[k]
        rows.append([
            n,
            f"{m['mae']:.3e}",
            f"{m['rmse']:.3e}",
            f"{m['r2']:.4f}",
            f"{m['ninja_r2']:.4f}",
            f"{m.get('picp_calibrated', m.get('picp', 0)):.4f}",
            f"{m.get('mpiw_calibrated', m.get('mpiw', 0)):.4f}",
            f"{m['feasible_fraction']:.4f}",
        ])

    col_labels = ["Model","MAE (W)","RMSE (W)","NSRDB R²","Ninja R²",
                  "PICP\n(calib.)","MPIW\n(calib.)","Feasible\nFraction"]

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center",
                   bbox=[0.0, 0.0, 1.0, 1.0])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.auto_set_column_width(list(range(len(col_labels))))
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c5f8a")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == 5:  # E = best Ninja
            cell.set_facecolor("#d6f0d1")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f6ff")
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.5)

    fig.suptitle("Figure 25.  Complete Ablation Metrics Summary Table",
                 fontsize=11, fontweight="bold", y=0.98)
    save(fig, "fig25_metrics_table")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 26 — NSRDB multi-metric progression bar (phases 3→5→6)
# ══════════════════════════════════════════════════════════════════════════════
def fig26_phase_progression() -> None:
    ph5  = load_json(ART / "metrics" / "phase5_comparison.json")
    ph6  = load_json(ART / "metrics" / "phase6_comparison.json")

    models = ["PCNN\n(Ph.3)", "AR-PCNN\n(Ph.5)", "CD-MT\n(Ph.6)"]
    nsrdb_mae  = [ph5["nsrdb_test"]["baseline_pcnn"]["mae"],
                  ph5["nsrdb_test"]["ar_pcnn"]["mae"],
                  ph6["nsrdb_test"]["ar_pcnn_cd_multitask"]["mae"]]
    ninja_r2   = [ph5["case1_ninja"]["baseline_pcnn"]["r2"],
                  ph5["case1_ninja"]["ar_pcnn"]["r2"],
                  ph6["ninja_full_2019"]["ar_pcnn_cd_multitask_external"]["r2"]]
    picp_vals  = [ph5["uncertainty_test"]["baseline_pcnn_uncalibrated"]["picp"],
                  ph5["uncertainty_test"]["ar_pcnn_calibrated"]["picp"],
                  ph6["uncertainty"]["cd_multitask_calibrated"]["picp"]]

    colors3 = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), constrained_layout=True)

    for ax, vals, logy, ylabel, title, fmt in [
        (axes[0], nsrdb_mae, True,  "NSRDB MAE (W)",  "(a)  NSRDB MAE Across Phases", "{:.2e}"),
        (axes[1], ninja_r2,  False, "Ninja R²",        "(b)  Cross-Domain R² Progression", "{:.4f}"),
        (axes[2], picp_vals, False, "PICP (—)",        "(c)  PICP Calibration Progress", "{:.4f}"),
    ]:
        bars = ax.bar(models, vals, color=colors3, alpha=0.85, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * (3.0 if logy else 1.0) + (0 if logy else 0.01),
                    fmt.format(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")

    axes[2].axhline(0.95, color="#444444", linewidth=1.2, linestyle="--",
                    label="Target PICP = 0.95")
    axes[2].legend(fontsize=8)

    fig.suptitle("Figure 26.  Phased Research Progression — MAE, Ninja R², and PICP",
                 fontsize=11, fontweight="bold")
    save(fig, "fig26_phase_progression")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 27 — Audit result summary (178/178 pass chart)
# ══════════════════════════════════════════════════════════════════════════════
def fig27_audit_summary() -> None:
    audit = load_json(ART / "metrics" / "phase8_audit.json")
    conf  = audit["confidence"]

    groups = list(conf.keys())
    scores = [conf[g]["score"] for g in groups]
    n_pass = [conf[g]["n_pass"] for g in groups]
    n_chk  = [conf[g]["n_checks"] for g in groups]

    short_labels = {
        "phase5_nsrdb_pcnn_vs_ar":    "Ph.5 NSRDB\n(PCNN vs AR)",
        "phase5_case1_ninja":          "Ph.5 Ninja\nCase-1",
        "phase5_uncertainty":          "Ph.5 UQ",
        "phase6_multitask":            "Ph.6\nMultitask",
        "phase6_finetune":             "Ph.6\nFinetune",
        "phase7_ablation_table":       "Ph.7 Ablation\nTable",
        "leakage_and_masks":           "Leakage /\nMasks",
        "figures":                     "Figures\nExist",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    labels = [short_labels.get(g, g) for g in groups]
    colors_audit = [PALETTE["tertiary"] if s == 1.0 else PALETTE["quaternary"] for s in scores]

    # (a) pass counts
    bars = axes[0].bar(labels, n_pass, color=colors_audit, alpha=0.85,
                       edgecolor="white", width=0.55)
    for bar, v in zip(bars, n_pass):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.3, str(v),
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Checks Passed")
    axes[0].set_title("(a)  Checks Passed per Audit Category")
    axes[0].tick_params(axis="x", labelsize=8)

    # (b) donut chart
    total_pass = sum(n_pass); total_all = sum(n_chk)
    total_fail = total_all - total_pass
    wedges, texts, autotexts = axes[1].pie(
        [total_pass, total_fail],
        labels=["PASS", "FAIL"],
        colors=[PALETTE["tertiary"], PALETTE["quaternary"]],
        autopct="%1.0f%%", startangle=90,
        textprops={"fontsize": 10},
        wedgeprops={"width": 0.5, "edgecolor": "white"},
        pctdistance=0.75,
    )
    axes[1].text(0, 0, f"{total_pass}/{total_all}",
                 ha="center", va="center", fontsize=14, fontweight="bold",
                 color=PALETTE["tertiary"])
    axes[1].set_title(f"(b)  Overall Audit Result — {total_pass}/{total_all} PASS")

    fig.suptitle("Figure 27.  Phase 8 Independent Metric Audit — 178/178 Checks Passed",
                 fontsize=11, fontweight="bold")
    save(fig, "fig27_audit_summary")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 28 — Residual magnitude vs GHI (AR-PCNN vs CD-Multitask)
# ══════════════════════════════════════════════════════════════════════════════
def fig28_residual_vs_ghi() -> None:
    arpc_npz = load_npz(ART / "metrics" / "ar_pcnn_predictions_test.npz")
    cdmt_npz = load_npz(ART / "metrics" / "ar_pcnn_cd_multitask_test_arrays.npz")
    test_df  = load_test_raw()

    rng = np.random.default_rng(7)
    ghi = test_df["GHI"].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, npz, label, color in [
        (axes[0], arpc_npz, "AR-PCNN",     PALETTE["tertiary"]),
        (axes[1], cdmt_npz, "CD-Multitask", PALETTE["secondary"]),
    ]:
        res = npz.get("residual", npz.get("y_pred", None) - npz.get("y_true", None)
                      if "y_pred" in npz else None)
        if res is None:
            ax.text(0.5, 0.5, "No residual data", transform=ax.transAxes, ha="center")
            continue
        res = res.flatten()
        g   = ghi[:len(res)]
        idx = rng.choice(len(g), min(2500, len(g)), replace=False)
        ax.scatter(g[idx], np.abs(res[idx]), alpha=0.25, s=5,
                   color=color, rasterized=True)
        # binned mean
        edges = np.linspace(0, g.max(), 20)
        bx = 0.5 * (edges[:-1] + edges[1:])
        by = [np.abs(res[(g >= edges[i]) & (g < edges[i+1])]).mean()
              for i in range(len(edges) - 1)]
        ax.plot(bx, by, "o-", color="#333333", linewidth=1.8,
                markersize=4, label="Binned mean |r|")
        ax.set_xlabel("GHI (W/m²)")
        ax.set_ylabel("|Residual| (W)")
        ax.set_title(f"({chr(97 + list([axes[0], axes[1]]).index(ax))})  {label}")
        ax.legend(fontsize=8)

    fig.suptitle("Figure 28.  Residual Magnitude vs. GHI — AR-PCNN and CD-Multitask",
                 fontsize=11, fontweight="bold")
    save(fig, "fig28_residual_vs_ghi")



# ══════════════════════════════════════════════════════════════════════════════
# FIG 29 — Ninja scatter: CD-Multitask actual vs predicted (kW)
# ══════════════════════════════════════════════════════════════════════════════
def fig29_ninja_actual_vs_predicted() -> None:
    cdmt_npz = load_npz(ART / "metrics" / "ar_pcnn_cd_multitask_ninja_full_external.npz")
    rng = np.random.default_rng(3)

    keys_yt = [k for k in cdmt_npz if "true" in k.lower()]
    keys_yp = [k for k in cdmt_npz if "pred" in k.lower() and "true" not in k.lower()]
    if not keys_yt or not keys_yp:
        print("  ⚠  Ninja NPZ key mismatch — skipping fig29")
        return

    yt = cdmt_npz[keys_yt[0]].flatten()
    yp = cdmt_npz[keys_yp[0]].flatten()
    idx = rng.choice(len(yt), min(3000, len(yt)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

    # (a) scatter
    axes[0].scatter(yt[idx], yp[idx], alpha=0.3, s=6, color=PALETTE["secondary"],
                    rasterized=True)
    lim = max(yt.max(), yp.max()) * 1.05
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Perfect fit")
    axes[0].set_xlabel("Observed Power (kW)")
    axes[0].set_ylabel("Predicted Power (kW)")
    r2_val = float(1 - np.sum((yt - yp)**2) / np.sum((yt - yt.mean())**2))
    axes[0].set_title(f"(a)  CD-Multitask — Ninja Actual vs Predicted\n(R² = {r2_val:.4f})")
    axes[0].legend(fontsize=8)

    # (b) error histogram
    err = yp - yt
    axes[1].hist(err, bins=70, color=PALETTE["secondary"], alpha=0.75,
                 edgecolor="white", linewidth=0.3, density=True)
    axes[1].axvline(0,         color="#333333", linewidth=1.4, linestyle="--")
    axes[1].axvline(err.mean(), color=PALETTE["quaternary"], linewidth=1.4,
                    label=f"Mean error = {err.mean():.4f} kW")
    axes[1].set_xlabel("Prediction Error (kW)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("(b)  Error Distribution — Renewables.ninja External Head")
    axes[1].legend(fontsize=8)

    fig.suptitle("Figure 29.  Cross-Domain Prediction — CD-Multitask on Renewables.ninja (10 kW System)",
                 fontsize=11, fontweight="bold")
    save(fig, "fig29_ninja_actual_vs_predicted")


# ══════════════════════════════════════════════════════════════════════════════
# COPY existing publication-quality figures with canonical names
# ══════════════════════════════════════════════════════════════════════════════
def copy_existing_figures() -> None:
    SRC7  = FIGS_SRC / "phase7_publication"
    SRC9  = FIGS_SRC / "phase9"
    SRC   = FIGS_SRC

    copies = [
        # Architecture & workflow
        (SRC7 / "architecture_schematic.png",     "fig30_architecture_schematic"),
        (SRC7 / "workflow_schematic.png",          "fig31_workflow_schematic"),
        # Ablation
        (SRC7 / "ablation_comparison_bars.png",    "fig32_ablation_bars"),
        # UQ calibration
        (SRC7 / "uncertainty_calibration_D.png",   "fig33_uq_calibration"),
        # Error analysis
        (SRC7 / "error_analysis_comparison.png",   "fig34_error_analysis"),
        (SRC7 / "error_by_regime.png",             "fig35_error_by_regime"),
        # Interpretability
        (SRC7 / "interpretability_C.png",          "fig36_interpretability_C"),
        (SRC7 / "interpretability_E.png",          "fig37_interpretability_E"),
        # EDA originals
        (SRC  / "correlation_heatmap.png",         "fig38_correlation_heatmap_eda"),
        (SRC  / "target_distribution.png",         "fig39_target_distribution_eda"),
        (SRC  / "diurnal_profile.png",             "fig40_diurnal_profile_eda"),
        (SRC  / "seasonal_monthly.png",            "fig41_seasonal_monthly_eda"),
        # Phase 6 cross-domain
        (SRC  / "phase6_multitask_ninja_diag.png", "fig42_multitask_ninja_diag"),
        (SRC  / "phase6_multitask_nsrdb_scatter.png","fig43_multitask_nsrdb_scatter"),
        (SRC  / "phase6_multitask_uncertainty.png","fig44_multitask_uncertainty"),
        # Phase 9
        (SRC9 / "exp01_lambda_sensitivity.png",    "fig45_exp01_lambda"),
        (SRC9 / "exp02_gate_AR_PCNN.png",          "fig46_exp02_gate_ar"),
        (SRC9 / "exp02_gate_CD_Multitask.png",     "fig47_exp02_gate_cd"),
        (SRC9 / "exp03_residual_analysis.png",     "fig48_exp03_residual"),
        (SRC9 / "exp04_multi_seed_stability.png",  "fig49_exp04_multiseed"),
        (SRC9 / "exp05_runtime_complexity.png",    "fig50_exp05_runtime"),
        (SRC9 / "exp06_importance_physics_ar.png", "fig51_exp06_importance"),
        (SRC9 / "exp07_pca_after_multitask_CD.png","fig52_exp07_pca_after"),
        (SRC9 / "exp07_pca_before_multitask_AR.png","fig53_exp07_pca_before"),
        (SRC9 / "exp08_regime_errors.png",         "fig54_exp08_regime"),
        (SRC9 / "exp09_noise_robustness.png",      "fig55_exp09_noise"),
    ]
    for src_path, dest_name in copies:
        copy_existing(src_path, dest_name)



# ══════════════════════════════════════════════════════════════════════════════
# MAIN — run all generators with graceful per-figure error handling
# ══════════════════════════════════════════════════════════════════════════════
GENERATORS = [
    fig01_dataset_overview,
    fig02_correlation_heatmap,
    fig03_feature_distributions,
    fig04_diurnal_seasonal,
    fig05_preprocessing_pipeline,
    fig06_data_splits,
    fig07_feature_importance,
    fig08_physics_target,
    fig09_model_params,
    fig10_training_curves,
    fig11_actual_vs_predicted,
    fig12_error_distribution,
    fig13_residual_analysis,
    fig14_model_comparison,
    fig15_cross_domain_comparison,
    fig16_lambda_sensitivity,
    fig17_multi_seed,
    fig18_gate_interpretability,
    fig19_uncertainty,
    fig20_regime_errors,
    fig21_noise_robustness,
    fig22_pca_embeddings,
    fig23_radar_chart,
    fig24_loss_decomposition,
    fig25_metrics_table,
    fig26_phase_progression,
    fig27_audit_summary,
    fig28_residual_vs_ghi,
    fig29_ninja_actual_vs_predicted,
]


def main() -> None:
    print(f"\n{'='*60}")
    print("  Solar-PCNN Figure Generator")
    print(f"  Output → {OUT}")
    print(f"{'='*60}\n")

    generated, failed = [], []

    # Generated figures
    for fn in GENERATORS:
        try:
            fn()
            generated.append(fn.__name__)
        except Exception as exc:
            print(f"  ✗  {fn.__name__} FAILED: {exc}")
            failed.append((fn.__name__, str(exc)))

    # Copy existing publication figures
    print("\n--- Copying existing figures ---")
    try:
        copy_existing_figures()
    except Exception as exc:
        print(f"  ✗  copy_existing_figures FAILED: {exc}")
        failed.append(("copy_existing_figures", str(exc)))

    # Summary
    all_pngs = sorted(OUT.glob("*.png"))
    print(f"\n{'='*60}")
    print(f"  Generated:  {len(generated)} new figures")
    print(f"  Failed:     {len(failed)}")
    print(f"  Total PNGs in {OUT.name}: {len(all_pngs)}")
    print(f"{'='*60}\n")

    if failed:
        print("Failed functions:")
        for name, msg in failed:
            print(f"  - {name}: {msg}")

    # Write inventory JSON
    inventory = []
    for p in all_pngs:
        inventory.append({"file": p.name, "path": str(p.relative_to(ROOT))})
    inv_path = OUT / "figure_inventory.json"
    with open(inv_path, "w") as f:
        json.dump(inventory, f, indent=2)
    print(f"\n  Figure inventory written → {inv_path.name}\n")


if __name__ == "__main__":
    main()
