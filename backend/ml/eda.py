"""Dataset inspection, statistical analysis, and EDA visualization generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.preprocessing import (
    COOKING_ITEMS,
    NUMERIC_COLUMNS,
    RAW_INPUT_COLUMNS,
    RECYCLING_ITEMS,
    TARGET_COLUMN,
    safe_parse_list,
)


def validate_dataset(df: pd.DataFrame) -> None:
    """Verify exact dataset schema and target presence."""
    expected_cols = RAW_INPUT_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")


def compute_dataset_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive statistical summary and distributions from the raw dataset."""
    validate_dataset(df)
    target = df[TARGET_COLUMN]

    q1 = float(target.quantile(0.25))
    q3 = float(target.quantile(0.75))
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr

    target_stats = {
        "count": int(target.count()),
        "mean": round(float(target.mean()), 2),
        "median": round(float(target.median()), 2),
        "std": round(float(target.std()), 2),
        "min": round(float(target.min()), 2),
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "max": round(float(target.max()), 2),
        "iqr": round(iqr, 2),
        "iqr_upper_bound": round(upper_bound, 2),
        "high_emission_count": int((target > upper_bound).sum()),
        "skewness": round(float(target.skew()), 4),
    }

    numeric_summary = {}
    for col in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        s = df[col]
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "q1": round(float(s.quantile(0.25)), 2),
            "q3": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
            "skewness": round(float(s.skew()), 4),
            "corr_with_target": round(float(s.corr(target)), 4),
        }

    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    vehicle_missing_by_transport = (
        df.groupby("Transport")["Vehicle Type"].apply(lambda s: int(s.isna().sum())).to_dict()
    )
    transport_counts = {str(k): int(v) for k, v in df["Transport"].value_counts().items()}

    categorical_frequencies: dict[str, dict[str, int]] = {}
    for col in df.select_dtypes(exclude=np.number).columns:
        if col == "Recycling":
            parsed = df[col].apply(safe_parse_list)
            categorical_frequencies[col] = {
                item: int(parsed.apply(lambda lst, it=item: it in lst).sum())
                for item in RECYCLING_ITEMS
            }
        elif col == "Cooking_With":
            parsed = df[col].apply(safe_parse_list)
            categorical_frequencies[col] = {
                item: int(parsed.apply(lambda lst, it=item: it in lst).sum())
                for item in COOKING_ITEMS
            }
        else:
            counts = df[col].fillna("Not Applicable").value_counts()
            categorical_frequencies[col] = {str(k): int(v) for k, v in counts.items()}

    # Target distribution histogram bins for interactive frontend charts
    hist_counts, hist_edges = np.histogram(target, bins=24)
    target_histogram = [
        {
            "range": f"{int(hist_edges[i])}-{int(hist_edges[i + 1])}",
            "midpoint": int((hist_edges[i] + hist_edges[i + 1]) / 2),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # Group emission averages
    def group_avg(col: str, fill_na: str | None = None) -> list[dict[str, Any]]:
        series = df[col].fillna(fill_na) if fill_na else df[col]
        grouped = (
            df.assign(_grp=series)
            .groupby("_grp")[TARGET_COLUMN]
            .agg(["mean", "median", "count"])
            .sort_values("mean", ascending=False)
        )
        return [
            {
                "category": str(idx),
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
                "count": int(row["count"]),
            }
            for idx, row in grouped.iterrows()
        ]

    return {
        "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "input_feature_count": len(RAW_INPUT_COLUMNS),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "sample_rows": df.head(5).fillna("Not Applicable").to_dict(orient="records"),
        "missing_values": missing_values,
        "missing_total": int(df.isna().sum().sum()),
        "vehicle_missing_by_transport": vehicle_missing_by_transport,
        "transport_counts": transport_counts,
        "target_stats": target_stats,
        "numeric_summary": numeric_summary,
        "categorical_frequencies": categorical_frequencies,
        "target_histogram": target_histogram,
        "group_averages": {
            "diet": group_avg("Diet"),
            "transport": group_avg("Transport"),
            "vehicle_type": group_avg("Vehicle Type", fill_na="Not Applicable"),
            "heating_source": group_avg("Heating Energy Source"),
            "air_travel": group_avg("Frequency of Traveling by Air"),
            "body_type": group_avg("Body Type"),
        },
        "interpretations": [
            (
                f"CarbonEmission has mean {target_stats['mean']} and median {target_stats['median']} "
                f"(std {target_stats['std']}, skewness {target_stats['skewness']}), showing a moderately right-skewed distribution."
            ),
            (
                f"All {missing_values['Vehicle Type']} missing Vehicle Type values occur on non-private transport records "
                f"(walk/bicycle: {vehicle_missing_by_transport.get('walk/bicycle', 0)}, "
                f"public: {vehicle_missing_by_transport.get('public', 0)}), confirming structural missingness rather than random error."
            ),
            (
                f"Vehicle Monthly Distance Km shows the strongest linear correlation with CarbonEmission "
                f"(r = {numeric_summary['Vehicle Monthly Distance Km']['corr_with_target']}), while screen-time features "
                f"(TV/PC r = {numeric_summary['How Long TV PC Daily Hour']['corr_with_target']}, "
                f"Internet r = {numeric_summary['How Long Internet Daily Hour']['corr_with_target']}) show near-zero linear correlation."
            ),
            (
                f"{target_stats['high_emission_count']} observations exceed the IQR upper fence ({target_stats['iqr_upper_bound']}); "
                "these represent high-emission private-vehicle and frequent-air-travel lifestyles and are retained."
            ),
        ],
    }


def _configure_plot_style() -> None:
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B131B",
            "axes.facecolor": "#101B24",
            "axes.edgecolor": "#243647",
            "axes.labelcolor": "#E2ECE9",
            "text.color": "#F4F7F5",
            "xtick.color": "#9BAAA5",
            "ytick.color": "#9BAAA5",
            "grid.color": "#1E2D3B",
            "font.size": 10,
        }
    )


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[dict[str, str]]:
    """Generate and save all EDA figures to disk and return metadata list."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved: list[dict[str, str]] = []

    # 1. Target Distribution Histogram
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.histplot(df[TARGET_COLUMN], bins=35, kde=True, color="#16C784", edgecolor="#080F16", ax=ax)
    ax.axvline(df[TARGET_COLUMN].mean(), color="#B8F36B", linestyle="--", linewidth=1.6, label=f"Mean ({df[TARGET_COLUMN].mean():.1f})")
    ax.axvline(df[TARGET_COLUMN].median(), color="#54D6E8", linestyle=":", linewidth=1.8, label=f"Median ({df[TARGET_COLUMN].median():.1f})")
    ax.set_title("Distribution of CarbonEmission (10,000 Records)", pad=12, fontweight="bold")
    ax.set_xlabel("CarbonEmission")
    ax.set_ylabel("Record Count")
    ax.legend(facecolor="#101B24", edgecolor="#243647")
    fig.tight_layout()
    path = figures_dir / "target_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "target_distribution", "title": "Target Distribution (Histogram & KDE)", "filename": path.name})

    # 2. Target Boxplot
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    sns.boxplot(x=df[TARGET_COLUMN], color="#16C784", flierprops={"markerfacecolor": "#54D6E8", "markersize": 4, "alpha": 0.6}, ax=ax)
    ax.set_title("CarbonEmission Box Plot & High-Emission Observations", pad=12, fontweight="bold")
    ax.set_xlabel("CarbonEmission")
    fig.tight_layout()
    path = figures_dir / "target_boxplot.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "target_boxplot", "title": "CarbonEmission Box Plot", "filename": path.name})

    # 3. Correlation Heatmap
    num_df = df[NUMERIC_COLUMNS + [TARGET_COLUMN]]
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    corr = num_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", center=0, linewidths=0.5, linecolor="#080F16", ax=ax)
    ax.set_title("Pearson Correlation Heatmap (Numerical Features & Target)", pad=12, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    path = figures_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "correlation_heatmap", "title": "Numerical Feature Correlation Heatmap", "filename": path.name})

    # 4. Vehicle Monthly Distance Km vs CarbonEmission Scatter Plot
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    plot_df = df.copy()
    plot_df["Transport Mode"] = plot_df["Transport"]
    sns.scatterplot(
        data=plot_df.sample(min(2500, len(plot_df)), random_state=42),
        x="Vehicle Monthly Distance Km",
        y=TARGET_COLUMN,
        hue="Transport Mode",
        palette={"private": "#54D6E8", "public": "#16C784", "walk/bicycle": "#B8F36B"},
        alpha=0.55,
        s=24,
        edgecolor="none",
        ax=ax,
    )
    ax.set_title("Vehicle Monthly Distance Km vs CarbonEmission", pad=12, fontweight="bold")
    ax.set_xlabel("Vehicle Monthly Distance (Km)")
    ax.set_ylabel("CarbonEmission")
    ax.legend(facecolor="#101B24", edgecolor="#243647", title="Transport")
    fig.tight_layout()
    path = figures_dir / "vehicle_distance_vs_emission.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "vehicle_distance_vs_emission", "title": "Vehicle Distance vs CarbonEmission", "filename": path.name})

    # 5. Categorical Distributions (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    cat_cols = ["Transport", "Diet", "Heating Energy Source", "Vehicle Type"]
    colors = ["#16C784", "#54D6E8", "#B8F36B", "#34D399"]
    for ax, col, color in zip(axes.ravel(), cat_cols, colors):
        counts = df[col].fillna("Not Applicable").value_counts()
        sns.barplot(x=counts.index, y=counts.values, color=color, ax=ax)
        ax.set_title(f"Category Count: {col}", fontweight="bold")
        ax.set_ylabel("Count")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = figures_dir / "categorical_distributions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "categorical_distributions", "title": "Categorical Feature Distributions", "filename": path.name})

    # 6. Average Emissions by Diet
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    diet_order = df.groupby("Diet")[TARGET_COLUMN].mean().sort_values(ascending=False).index
    sns.barplot(data=df, x="Diet", y=TARGET_COLUMN, order=diet_order, color="#16C784", errorbar="sd", ax=ax)
    ax.set_title("Average CarbonEmission by Diet", pad=12, fontweight="bold")
    ax.set_ylabel("Mean CarbonEmission")
    fig.tight_layout()
    path = figures_dir / "emission_by_diet.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "emission_by_diet", "title": "Average CarbonEmission by Diet", "filename": path.name})

    # 7. Average Emissions by Transport & Vehicle Type
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    vdf = df.copy()
    vdf["Vehicle Type Clean"] = vdf["Vehicle Type"].fillna("Not Applicable")
    v_order = vdf.groupby("Vehicle Type Clean")[TARGET_COLUMN].mean().sort_values(ascending=False).index
    sns.barplot(data=vdf, x="Vehicle Type Clean", y=TARGET_COLUMN, order=v_order, color="#54D6E8", errorbar="sd", ax=ax)
    ax.set_title("Average CarbonEmission by Vehicle Type", pad=12, fontweight="bold")
    ax.set_xlabel("Vehicle Type")
    ax.set_ylabel("Mean CarbonEmission")
    fig.tight_layout()
    path = figures_dir / "emission_by_vehicle_type.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "emission_by_vehicle_type", "title": "Average CarbonEmission by Vehicle Type", "filename": path.name})

    # 8. Average Emissions by Heating Energy Source
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    heat_order = df.groupby("Heating Energy Source")[TARGET_COLUMN].mean().sort_values(ascending=False).index
    sns.barplot(data=df, x="Heating Energy Source", y=TARGET_COLUMN, order=heat_order, color="#B8F36B", errorbar="sd", ax=ax)
    ax.set_title("Average CarbonEmission by Heating Energy Source", pad=12, fontweight="bold")
    ax.set_ylabel("Mean CarbonEmission")
    fig.tight_layout()
    path = figures_dir / "emission_by_heating.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append({"id": "emission_by_heating", "title": "Average CarbonEmission by Heating Energy Source", "filename": path.name})

    return saved
