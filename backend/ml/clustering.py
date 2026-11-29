"""Unsupervised K-Means lifestyle segmentation, Elbow/Silhouette selection, PCA, and dynamic naming."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from ml.eda import _configure_plot_style
from ml.preprocessing import (
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
    CarbonFeatureEngineer,
    build_preprocessor,
)

CLUSTER_PALETTE = ["#16C784", "#54D6E8", "#B8F36B", "#F5B841", "#A78BFA", "#F87171"]


def _select_optimal_k(k_metrics: list[dict[str, Any]]) -> tuple[int, str]:
    """Select an interpretable, quantitatively supported K from K=2..8 evaluation."""
    by_k = {item["k"]: item for item in k_metrics}
    candidates = [item for item in k_metrics if 3 <= item["k"] <= 5]
    best_cand = max(candidates, key=lambda x: x["silhouette_score"])

    k3 = by_k.get(3)
    k_overall_best = max(k_metrics, key=lambda x: x["silhouette_score"])

    if k3 is not None and (best_cand["silhouette_score"] - k3["silhouette_score"]) <= 0.015:
        chosen_k = 3
        rationale = (
            f"Selected K=3 (Silhouette = {k3['silhouette_score']:.4f}, Inertia = {k3['inertia']:.1f}) because it captures "
            "clear lifestyle separation with high interpretability while remaining within 0.015 of the peak 3–5 cluster silhouette "
            f"(K={best_cand['k']}: {best_cand['silhouette_score']:.4f}; overall sweep peak K={k_overall_best['k']}: {k_overall_best['silhouette_score']:.4f})."
        )
    else:
        chosen_k = int(best_cand["k"])
        rationale = (
            f"Selected K={chosen_k} (Silhouette = {best_cand['silhouette_score']:.4f}, Inertia = {best_cand['inertia']:.1f}) "
            "as the highest-silhouette segmentation across interpretable lifestyle group counts (K=3 to 5), balancing "
            f"cluster cohesion and elbow inertia reduction (overall K=2..8 peak at K={k_overall_best['k']}: {k_overall_best['silhouette_score']:.4f})."
        )
    return chosen_k, rationale


def _build_dynamic_cluster_identity(
    cluster_id: int,
    cluster_eng_df: pd.DataFrame,
    global_eng_df: pd.DataFrame,
    used_names: set[str],
) -> tuple[str, str, list[str]]:
    """Derive human-readable cluster name, explanation, and distinguishing characteristics without using CarbonEmission."""
    n_cluster = len(cluster_eng_df)
    priv_rate = float((cluster_eng_df["Transport"] == "private").mean())
    global_priv_rate = float((global_eng_df["Transport"] == "private").mean())

    walk_rate = float((cluster_eng_df["Transport"] == "walk/bicycle").mean())
    public_rate = float((cluster_eng_df["Transport"] == "public").mean())
    non_priv_rate = walk_rate + public_rate
    global_non_priv = 1.0 - global_priv_rate

    dist_mean = float(cluster_eng_df["Vehicle Monthly Distance Km"].mean())
    global_dist_mean = float(global_eng_df["Vehicle Monthly Distance Km"].mean())
    global_dist_std = max(1e-6, float(global_eng_df["Vehicle Monthly Distance Km"].std()))
    dist_z = (dist_mean - global_dist_mean) / global_dist_std

    elec_rate = float((cluster_eng_df["Vehicle Type"] == "electric").mean())
    hybrid_rate = float((cluster_eng_df["Vehicle Type"] == "hybrid").mean())
    fossil_veh_rate = float(cluster_eng_df["Vehicle Type"].isin(["petrol", "diesel", "lpg"]).mean())
    global_fossil_veh = float(global_eng_df["Vehicle Type"].isin(["petrol", "diesel", "lpg"]).mean())

    air_freq_rate = float(
        cluster_eng_df["Frequency of Traveling by Air"].isin(["frequently", "very frequently"]).mean()
    )
    global_air_freq = float(
        global_eng_df["Frequency of Traveling by Air"].isin(["frequently", "very frequently"]).mean()
    )

    clothes_mean = float(cluster_eng_df["How Many New Clothes Monthly"].mean())
    global_clothes_mean = float(global_eng_df["How Many New Clothes Monthly"].mean())
    global_clothes_std = max(1e-6, float(global_eng_df["How Many New Clothes Monthly"].std()))
    clothes_z = (clothes_mean - global_clothes_mean) / global_clothes_std

    grocery_mean = float(cluster_eng_df["Monthly Grocery Bill"].mean())
    global_grocery_mean = float(global_eng_df["Monthly Grocery Bill"].mean())
    global_grocery_std = max(1e-6, float(global_eng_df["Monthly Grocery Bill"].std()))
    grocery_z = (grocery_mean - global_grocery_mean) / global_grocery_std

    waste_mean = float(cluster_eng_df["Waste Bag Weekly Count"].mean())
    global_waste_mean = float(global_eng_df["Waste Bag Weekly Count"].mean())
    global_waste_std = max(1e-6, float(global_eng_df["Waste Bag Weekly Count"].std()))
    waste_z = (waste_mean - global_waste_mean) / global_waste_std

    coal_wood_rate = float(cluster_eng_df["Heating Energy Source"].isin(["coal", "wood"]).mean())
    global_coal_wood = float(global_eng_df["Heating Energy Source"].isin(["coal", "wood"]).mean())

    eff_no_rate = float((cluster_eng_df["Energy efficiency"] == "No").mean())
    global_eff_no = float((global_eng_df["Energy efficiency"] == "No").mean())

    recycle_cols = [c for c in global_eng_df.columns if c.startswith("recycle_")]
    avg_recycled = float(cluster_eng_df[recycle_cols].sum(axis=1).mean())
    global_recycled = float(global_eng_df[recycle_cols].sum(axis=1).mean())

    screen_mean = float(
        (cluster_eng_df["How Long TV PC Daily Hour"] + cluster_eng_df["How Long Internet Daily Hour"]).mean()
    )
    global_screen = float(
        (global_eng_df["How Long TV PC Daily Hour"] + global_eng_df["How Long Internet Daily Hour"]).mean()
    )
    global_screen_std = max(
        1e-6,
        float((global_eng_df["How Long TV PC Daily Hour"] + global_eng_df["How Long Internet Daily Hour"]).std()),
    )
    screen_z = (screen_mean - global_screen) / global_screen_std

    # Score candidate lifestyle traits deterministically from actual feature divergence vs dataset
    candidates: list[tuple[float, str, str]] = [
        (
            max(priv_rate - global_priv_rate, 0) * 2.2 + max(dist_z, 0) + max(fossil_veh_rate - global_fossil_veh, 0),
            "Frequent Road Travelers",
            f"Private vehicle commute ({priv_rate * 100:.1f}% vs {global_priv_rate * 100:.1f}% dataset avg) and {dist_mean:,.0f} km/month average travel",
        ),
        (
            max(non_priv_rate - global_non_priv, 0) * 2.2 + max(-dist_z, 0) * 0.8,
            "Public Transit & Active Commuters",
            f"{non_priv_rate * 100:.1f}% non-private travel (walk/bicycle {walk_rate * 100:.1f}%, public transit {public_rate * 100:.1f}%)",
        ),
        (
            max(air_freq_rate - global_air_freq, 0) * 2.5,
            "Frequent Air Travelers",
            f"Higher frequent/very frequent air travel share ({air_freq_rate * 100:.1f}% vs {global_air_freq * 100:.1f}% overall)",
        ),
        (
            max(coal_wood_rate - global_coal_wood, 0) * 1.8 + max(eff_no_rate - global_eff_no, 0) * 1.8,
            "Energy-Intensive Households",
            f"Higher solid-fuel heating ({coal_wood_rate * 100:.1f}%) or non-efficient appliance share ({eff_no_rate * 100:.1f}%)",
        ),
        (
            max(clothes_z, 0) * 0.9 + max(grocery_z, 0) * 0.7 + max(waste_z, 0) * 0.7,
            "High-Consumption Lifestyles",
            f"Higher monthly consumption ({clothes_mean:.1f} new clothes, ${grocery_mean:.0f} grocery, {waste_mean:.1f} waste bags/week)",
        ),
        (
            max(-clothes_z, 0) * 0.8 + max(-dist_z, 0) * 0.6 + max(avg_recycled - global_recycled, 0) * 0.5,
            "Low-Consumption & Eco-Minded Lifestyles",
            f"Lower travel distance ({dist_mean:,.0f} km/month) and modest new-clothing rate ({clothes_mean:.1f}/month)",
        ),
        (
            max(elec_rate + hybrid_rate, 0) * 1.6,
            "Clean-Vehicle Urban Commuters",
            f"Electric ({elec_rate * 100:.1f}%) and hybrid ({hybrid_rate * 100:.1f}%) private vehicle adoption",
        ),
        (
            max(screen_z, 0) * 1.1,
            "High Digital Activity Profiles",
            f"Above-average combined TV/PC & internet time ({screen_mean:.1f} hrs/day vs {global_screen:.1f} hrs/day avg)",
        ),
    ]

    candidates.sort(key=lambda item: item[0], reverse=True)

    chosen_name = "Balanced Lifestyle Group"
    for score, cand_name, _ in candidates:
        if score >= 0.35 and cand_name not in used_names:
            chosen_name = cand_name
            break
    if chosen_name in used_names:
        chosen_name = f"Balanced Lifestyle Group ({len(used_names) + 1})"
    used_names.add(chosen_name)

    # Build top distinguishing characteristics grounded in original-scale values
    characteristics: list[str] = []
    for score, _, trait_text in candidates:
        if score >= 0.20:
            characteristics.append(trait_text)
        if len(characteristics) >= 3:
            break

    top_diet = str(cluster_eng_df["Diet"].mode().iloc[0]) if n_cluster > 0 else "omnivore"
    characteristics.append(
        f"Most common diet: {top_diet}; average {avg_recycled:.1f} recycled materials & {dist_mean:,.0f} km/mo vehicle distance"
    )
    characteristics = characteristics[:4]

    description = (
        f"Identified from the 19 lifestyle features without using CarbonEmission ({n_cluster:,} training records). "
        + characteristics[0]
        + "."
    )
    return chosen_name, description, characteristics


def generate_clustering_figures(
    k_metrics: list[dict[str, Any]],
    selected_k: int,
    pca_points: list[dict[str, Any]],
    cluster_names: dict[int, str],
    explained_variance: dict[str, float],
    figures_dir: Path,
) -> list[dict[str, str]]:
    """Save Elbow curve, Silhouette score chart, and PCA 2D scatter visualization."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved: list[dict[str, str]] = []

    k_df = pd.DataFrame(k_metrics)

    # 1. Elbow Method
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(k_df["k"], k_df["inertia"], marker="o", color="#54D6E8", linewidth=2.2)
    sel_row = k_df[k_df["k"] == selected_k].iloc[0]
    ax.scatter([selected_k], [sel_row["inertia"]], color="#B8F36B", s=110, zorder=5, label=f"Selected K={selected_k}")
    ax.set_title("K-Means Elbow Method (Training Inertia vs K)", pad=12, fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax.set_xticks(k_df["k"].tolist())
    ax.legend(facecolor="#101B24", edgecolor="#243647")
    fig.tight_layout()
    p1 = figures_dir / "clustering_elbow_curve.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(
        {"id": "clustering_elbow_curve", "title": "K-Means Elbow Curve (K=2..8)", "filename": p1.name}
    )

    # 2. Silhouette Score Comparison
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bar_colors = ["#B8F36B" if int(k) == selected_k else "#16C784" for k in k_df["k"]]
    sns.barplot(data=k_df, x="k", y="silhouette_score", palette=bar_colors, hue="k", legend=False, ax=ax)
    ax.set_title("Silhouette Score Comparison Across K=2..8", pad=12, fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    fig.tight_layout()
    p2 = figures_dir / "clustering_silhouette_scores.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(
        {
            "id": "clustering_silhouette_scores",
            "title": "K-Means Silhouette Score Comparison (K=2..8)",
            "filename": p2.name,
        }
    )

    # 3. PCA Scatter Visualization
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    pca_df = pd.DataFrame(pca_points)
    for cid in sorted(pca_df["cluster_id"].unique()):
        sub = pca_df[pca_df["cluster_id"] == cid]
        color = CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            label=cluster_names.get(int(cid), f"Group {cid}"),
            color=color,
            alpha=0.68,
            s=28,
            edgecolor="none",
        )
    ax.set_title("PCA Lifestyle Segmentation (2D Projection)", pad=12, fontweight="bold")
    ax.set_xlabel(f"Principal Component 1 ({explained_variance['pc1'] * 100:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({explained_variance['pc2'] * 100:.1f}% variance)")
    ax.legend(facecolor="#101B24", edgecolor="#243647", loc="best", fontsize=8.5)
    fig.tight_layout()
    p3 = figures_dir / "clustering_pca_scatter.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(
        {"id": "clustering_pca_scatter", "title": "Lifestyle Clusters (2D PCA Projection)", "filename": p3.name}
    )

    return saved


def train_and_evaluate_clustering(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    figures_dir: Path,
) -> dict[str, Any]:
    """Fit unsupervised preprocessing, K-Means, and PCA strictly without CarbonEmission."""
    assert TARGET_COLUMN not in X_train.columns
    assert TARGET_COLUMN not in X_test.columns

    X_train_clean = X_train[RAW_INPUT_COLUMNS].copy()
    X_test_clean = X_test[RAW_INPUT_COLUMNS].copy()

    # Fit clustering preprocessing strictly on training features (target=None)
    cluster_preprocessor = build_preprocessor()
    X_tr_scaled = cluster_preprocessor.fit_transform(X_train_clean)
    X_te_scaled = cluster_preprocessor.transform(X_test_clean)

    # Investigate K=2..8 using Elbow Method (inertia) and Silhouette Score
    k_metrics: list[dict[str, Any]] = []
    for k in range(2, 9):
        print(f"      -> Evaluating K-Means for K={k}...", flush=True)
        km = KMeans(n_clusters=k, n_init=15, random_state=42)
        labels = km.fit_predict(X_tr_scaled)
        sil = float(silhouette_score(X_tr_scaled, labels))
        k_metrics.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )

    selected_k, selection_rationale = _select_optimal_k(k_metrics)

    kmeans_model = KMeans(n_clusters=selected_k, n_init=20, random_state=42)
    train_labels = kmeans_model.fit_predict(X_tr_scaled)
    test_labels = kmeans_model.predict(X_te_scaled)

    train_silhouette = round(float(silhouette_score(X_tr_scaled, train_labels)), 4)
    test_silhouette = round(float(silhouette_score(X_te_scaled, test_labels)), 4)

    # Fit 2D PCA strictly on training clustering features
    pca_transformer = PCA(n_components=2, random_state=42)
    train_pca = pca_transformer.fit_transform(X_tr_scaled)
    test_pca = pca_transformer.transform(X_te_scaled)
    var_ratio = pca_transformer.explained_variance_ratio_
    explained_variance = {
        "pc1": round(float(var_ratio[0]), 4),
        "pc2": round(float(var_ratio[1]), 4),
        "total": round(float(var_ratio[0] + var_ratio[1]), 4),
    }

    # Dynamic lifestyle profile naming on original-scale training features (without CarbonEmission)
    engineer = CarbonFeatureEngineer()
    X_train_eng = engineer.fit_transform(X_train_clean).reset_index(drop=True)
    X_test_eng = engineer.transform(X_test_clean).reset_index(drop=True)

    used_names: set[str] = set()
    cluster_names: dict[int, str] = {}
    cluster_descriptions: dict[int, str] = {}
    cluster_characteristics: dict[int, list[str]] = {}

    for cid in range(selected_k):
        mask = train_labels == cid
        name, desc, chars = _build_dynamic_cluster_identity(
            cid,
            X_train_eng.loc[mask],
            X_train_eng,
            used_names,
        )
        cluster_names[cid] = name
        cluster_descriptions[cid] = desc
        cluster_characteristics[cid] = chars

    # Post-hoc emission statistics across assigned records (train & test combined, without altering models)
    all_labels = np.concatenate([train_labels, test_labels])
    all_emissions = np.concatenate([np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float)])
    all_pca = np.vstack([train_pca, test_pca])
    total_records = len(all_labels)

    cluster_profiles: list[dict[str, Any]] = []
    for cid in range(selected_k):
        mask_all = all_labels == cid
        mask_train = train_labels == cid
        mask_test = test_labels == cid
        em_all = all_emissions[mask_all]
        c_train = X_train_eng.loc[mask_train]
        cluster_profiles.append(
            {
                "cluster_id": int(cid),
                "cluster_name": cluster_names[cid],
                "description": cluster_descriptions[cid],
                "distinguishing_characteristics": cluster_characteristics[cid],
                "color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                "record_count": int(mask_all.sum()),
                "train_record_count": int(mask_train.sum()),
                "test_record_count": int(mask_test.sum()),
                "population_percentage": round((int(mask_all.sum()) / total_records) * 100.0, 2),
                "mean_emission": round(float(np.mean(em_all)), 2),
                "median_emission": round(float(np.median(em_all)), 2),
                "min_emission": round(float(np.min(em_all)), 2),
                "max_emission": round(float(np.max(em_all)), 2),
                "profile_benchmarks": {
                    "avg_distance_km": round(float(c_train["Vehicle Monthly Distance Km"].mean()), 1),
                    "avg_grocery_bill": round(float(c_train["Monthly Grocery Bill"].mean()), 1),
                    "avg_new_clothes": round(float(c_train["How Many New Clothes Monthly"].mean()), 1),
                    "avg_waste_bags": round(float(c_train["Waste Bag Weekly Count"].mean()), 1),
                    "dominant_transport": str(c_train["Transport"].mode().iloc[0]),
                    "dominant_diet": str(c_train["Diet"].mode().iloc[0]),
                    "dominant_air_travel": str(c_train["Frequency of Traveling by Air"].mode().iloc[0]),
                    "dominant_energy_efficiency": str(c_train["Energy efficiency"].mode().iloc[0]),
                },
            }
        )

    # Sample 450 reproducible records for responsive frontend PCA scatterplot (from test split + proportional sample)
    rng = np.random.RandomState(42)
    sample_indices = rng.choice(len(all_labels), size=min(450, len(all_labels)), replace=False)
    pca_points = [
        {
            "pc1": round(float(all_pca[idx, 0]), 3),
            "pc2": round(float(all_pca[idx, 1]), 3),
            "cluster_id": int(all_labels[idx]),
            "cluster_name": cluster_names[int(all_labels[idx])],
            "carbon_emission": round(float(all_emissions[idx]), 2),
        }
        for idx in sample_indices
    ]

    figures = generate_clustering_figures(
        k_metrics=k_metrics,
        selected_k=selected_k,
        pca_points=pca_points,
        cluster_names=cluster_names,
        explained_variance=explained_variance,
        figures_dir=figures_dir,
    )

    report_payload = {
        "input_features_count": len(RAW_INPUT_COLUMNS),
        "target_excluded": True,
        "selected_k": int(selected_k),
        "selection_rationale": selection_rationale,
        "k_evaluation": k_metrics,
        "silhouette_score": train_silhouette,
        "test_silhouette_score": test_silhouette,
        "pca": {
            "n_components": 2,
            "explained_variance_ratio": explained_variance,
            "scatter_points": pca_points,
        },
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "cluster_descriptions": {str(k): v for k, v in cluster_descriptions.items()},
        "cluster_profiles": cluster_profiles,
        "evaluation_note": (
            "Unsupervised K-Means and preprocessing were fitted exclusively on the 8,000 training lifestyle features "
            "(without CarbonEmission), then applied to assign the 2,000 held-out test records. Post-hoc emission statistics "
            "describe observed group averages and reflect correlation rather than causal proof."
        ),
    }

    return {
        "kmeans_model": kmeans_model,
        "cluster_preprocessor": cluster_preprocessor,
        "pca_transformer": pca_transformer,
        "selected_k": selected_k,
        "report": report_payload,
        "figures": figures,
    }
