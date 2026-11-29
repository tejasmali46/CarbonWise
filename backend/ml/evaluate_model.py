"""Model evaluation, residual analysis, feature importance extraction, and plot generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from ml.eda import _configure_plot_style
from ml.preprocessing import RAW_INPUT_COLUMNS


def clean_feature_label(raw_name: str) -> str:
    """Convert ColumnTransformer output name into a readable feature label."""
    for prefix in ("num__", "cat__", "bin__"):
        if raw_name.startswith(prefix):
            raw_name = raw_name[len(prefix) :]
    if raw_name.startswith("recycle_"):
        return f"Recycling: {raw_name.replace('recycle_', '')}"
    if raw_name.startswith("cook_"):
        return f"Cooking: {raw_name.replace('cook_', '')}"
    return raw_name.replace("_", ": ", 1) if "_" in raw_name and not raw_name.startswith("Cooking") else raw_name


def map_transformed_to_raw_feature(raw_name: str) -> str:
    """Map a preprocessed feature name back to one of the 19 original input features."""
    stripped = raw_name
    for prefix in ("num__", "cat__", "bin__"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break
    if stripped.startswith("recycle_"):
        return "Recycling"
    if stripped.startswith("cook_"):
        return "Cooking_With"
    if stripped in RAW_INPUT_COLUMNS:
        return stripped
    for col in sorted(RAW_INPUT_COLUMNS, key=len, reverse=True):
        if stripped.startswith(f"{col}_"):
            return col
    return stripped


def extract_feature_importance(
    pipeline: Any,
    model_name: str,
    X_train: pd.DataFrame,
    top_n: int = 15,
    y_train: pd.Series | None = None,
) -> dict[str, Any]:
    """Extract model-appropriate global feature importance and baseline metadata."""
    if not hasattr(pipeline, "named_steps"):
        if y_train is not None and len(X_train) > 0:
            sample_n = min(1200, len(X_train))
            X_sub = X_train.iloc[:sample_n]
            y_sub = y_train.iloc[:sample_n]
            perm = permutation_importance(
                pipeline,
                X_sub,
                y_sub,
                n_repeats=4,
                random_state=42,
                scoring="r2",
                n_jobs=1,
            )
            rows = [
                {
                    "raw_feature": col,
                    "source_feature": col,
                    "feature": col,
                    "importance": round(float(max(0.0, imp)), 5),
                    "abs_importance": round(float(abs(imp)), 5),
                }
                for col, imp in zip(X_sub.columns, perm.importances_mean)
            ]
            df_imp = pd.DataFrame(rows).sort_values("abs_importance", ascending=False).reset_index(drop=True)
            return {
                "method": "permutation_importance",
                "model_name": model_name,
                "note": (
                    f"{model_name} permutation importance measures mean R² drop on training samples when each input "
                    "feature is shuffled. Reflects model reliance, not proven causation."
                ),
                "top_features": df_imp.head(top_n).to_dict(orient="records"),
                "all_features": df_imp.to_dict(orient="records"),
            }
        return {
            "method": "unsupported",
            "model_name": model_name,
            "note": f"{model_name} combines multiple pipelines without a single linear coefficient vector.",
            "top_features": [],
            "all_features": [],
        }

    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    col_transformer = pre.named_steps["columns"]
    feature_names = list(col_transformer.get_feature_names_out())

    if hasattr(model, "coef_"):
        X_train_transformed = pre.transform(X_train)
        feature_stds = np.std(X_train_transformed, axis=0)
        raw_coefs = np.asarray(model.coef_, dtype=float)
        # Standardised coefficient (effect per 1 SD of transformed feature) & raw model coefficient
        standardized_coefs = raw_coefs * feature_stds
        # Sort by absolute standardized effect (coef * std) so numerical & one-hot drivers are comparable
        rows = []
        for fname, raw_c, std_c in zip(feature_names, raw_coefs, standardized_coefs):
            rows.append(
                {
                    "raw_feature": fname,
                    "source_feature": map_transformed_to_raw_feature(fname),
                    "feature": clean_feature_label(fname),
                    "coefficient": round(float(raw_c), 3),
                    "standardized_effect": round(float(std_c), 3),
                    "abs_importance": round(float(abs(std_c)), 3),
                }
            )
        df_imp = pd.DataFrame(rows).sort_values("abs_importance", ascending=False).reset_index(drop=True)
        return {
            "method": "linear_coefficients",
            "model_name": model_name,
            "note": (
                "Linear Regression coefficients show the additive change in predicted CarbonEmission "
                "(per 1 SD for numerical features, or category presence for encoded features). "
                "Coefficients reflect model association, not proven causation."
            ),
            "top_features": df_imp.head(top_n).to_dict(orient="records"),
            "all_features": df_imp.to_dict(orient="records"),
        }

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
        rows = [
            {
                "raw_feature": fname,
                "source_feature": map_transformed_to_raw_feature(fname),
                "feature": clean_feature_label(fname),
                "importance": round(float(imp), 5),
                "abs_importance": round(float(imp), 5),
            }
            for fname, imp in zip(feature_names, importances)
        ]
        df_imp = pd.DataFrame(rows).sort_values("abs_importance", ascending=False).reset_index(drop=True)
        return {
            "method": "tree_feature_importances",
            "model_name": model_name,
            "note": (
                f"{model_name} feature importances measure relative impurity reduction across splits. "
                "Importance reflects model reliance, not proven causation."
            ),
            "top_features": df_imp.head(top_n).to_dict(orient="records"),
            "all_features": df_imp.to_dict(orient="records"),
        }

    return {
        "method": "unsupported",
        "model_name": model_name,
        "note": f"{model_name} does not expose native global coefficients or split-based feature importances.",
        "top_features": [],
        "all_features": [],
    }


def compute_linear_baseline(pipeline: Any, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Any] | None:
    """Compute exact training mean feature vector for additive linear prediction decomposition."""
    if not hasattr(pipeline, "named_steps"):
        return None
    model = pipeline.named_steps.get("model")
    if model is None or not hasattr(model, "coef_"):
        return None
    pre = pipeline.named_steps["preprocess"]
    X_tr = pre.transform(X_train)
    feature_names = list(pre.named_steps["columns"].get_feature_names_out())
    return {
        "train_mean_target": round(float(y_train.mean()), 4),
        "train_mean_transformed": [float(v) for v in np.mean(X_tr, axis=0)],
        "transformed_feature_names": feature_names,
        "source_features": [map_transformed_to_raw_feature(fn) for fn in feature_names],
    }


def generate_evaluation_figures(
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    best_model_name: str,
    feature_importance_info: dict[str, Any],
    figures_dir: Path,
) -> list[dict[str, str]]:
    """Generate and save model comparison, actual-vs-predicted, residual, and feature importance charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved: list[dict[str, str]] = []

    plot_df = comparison_df.sort_values("R2", ascending=False)

    # 1. R2 Comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=plot_df, x="Model", y="R2", color="#16C784", ax=ax)
    ax.set_ylim(max(0.0, float(plot_df["R2"].min()) - 0.1), 1.0)
    ax.set_title("Model Comparison: R² Score (Higher is Better)", pad=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=28)
    fig.tight_layout()
    p = figures_dir / "model_comparison_r2.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "model_comparison_r2", "title": "Model Comparison: R² Score", "filename": p.name})

    # 2. RMSE Comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=plot_df, x="Model", y="RMSE", color="#54D6E8", ax=ax)
    ax.set_title("Model Comparison: RMSE (Lower is Better)", pad=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=28)
    fig.tight_layout()
    p = figures_dir / "model_comparison_rmse.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "model_comparison_rmse", "title": "Model Comparison: RMSE", "filename": p.name})

    # 3. MAE Comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=plot_df, x="Model", y="MAE", color="#B8F36B", ax=ax)
    ax.set_title("Model Comparison: MAE (Lower is Better)", pad=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=28)
    fig.tight_layout()
    p = figures_dir / "model_comparison_mae.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "model_comparison_mae", "title": "Model Comparison: MAE", "filename": p.name})

    # 4. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    sns.scatterplot(x=y_test, y=y_pred, color="#54D6E8", alpha=0.45, s=22, edgecolor="none", ax=ax)
    lo = float(min(np.min(y_test), np.min(y_pred)))
    hi = float(max(np.max(y_test), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color="#B8F36B", linestyle="--", linewidth=1.8, label="Ideal Fit (y = x)")
    ax.set_title(f"Actual vs Predicted: {best_model_name}", pad=12, fontweight="bold")
    ax.set_xlabel("Actual CarbonEmission")
    ax.set_ylabel("Predicted CarbonEmission")
    ax.legend(facecolor="#101B24", edgecolor="#243647")
    fig.tight_layout()
    p = figures_dir / "actual_vs_predicted.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "actual_vs_predicted", "title": f"Actual vs Predicted ({best_model_name})", "filename": p.name})

    # 5. Residual Plot
    residuals = np.asarray(y_test) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.scatterplot(x=y_pred, y=residuals, color="#16C784", alpha=0.45, s=22, edgecolor="none", ax=ax)
    ax.axhline(0, color="#B8F36B", linestyle="--", linewidth=1.6)
    ax.set_title(f"Residual Analysis: {best_model_name}", pad=12, fontweight="bold")
    ax.set_xlabel("Predicted CarbonEmission")
    ax.set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    p = figures_dir / "residual_plot.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "residual_plot", "title": f"Residual Analysis ({best_model_name})", "filename": p.name})

    # 6. Residual Distribution
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    sns.histplot(residuals, bins=35, kde=True, color="#54D6E8", edgecolor="#080F16", ax=ax)
    ax.axvline(float(np.mean(residuals)), color="#B8F36B", linestyle="--", linewidth=1.5, label=f"Mean ({np.mean(residuals):.2f})")
    ax.set_title(f"Residual Distribution: {best_model_name}", pad=12, fontweight="bold")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Frequency")
    ax.legend(facecolor="#101B24", edgecolor="#243647")
    fig.tight_layout()
    p = figures_dir / "residual_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append({"id": "residual_distribution", "title": "Residual Distribution", "filename": p.name})

    # 7. Feature Importance
    top_feats = feature_importance_info.get("top_features", [])
    if top_feats:
        fi_df = pd.DataFrame(top_feats)
        val_col = "standardized_effect" if feature_importance_info["method"] == "linear_coefficients" else "importance"
        fig, ax = plt.subplots(figsize=(9.5, 6.0))
        colors = ["#16C784" if v >= 0 else "#54D6E8" for v in fi_df[val_col]]
        sns.barplot(data=fi_df, x=val_col, y="feature", palette=colors, hue="feature", legend=False, ax=ax)
        ax.axvline(0, color="#9BAAA5", linewidth=0.9)
        xlabel = "Standardised Coefficient (Effect per 1 SD)" if val_col == "standardized_effect" else "Relative Importance"
        ax.set_title(f"Top 15 Feature Drivers: {best_model_name}", pad=12, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        fig.tight_layout()
        p = figures_dir / "feature_importance.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append({"id": "feature_importance", "title": f"Top 15 Feature Drivers ({best_model_name})", "filename": p.name})

    return saved


def build_evaluation_payload(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    best_model: Pipeline,
    best_model_name: str,
    comparison_df: pd.DataFrame,
    tuning_info: dict[str, Any],
    cross_validation_info: dict[str, Any],
    feature_importance_info: dict[str, Any],
    secondary_tree_importance: dict[str, Any] | None,
    linear_baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build structured JSON evaluation data for backend analytics and model serving."""
    residuals = np.asarray(y_test, dtype=float) - np.asarray(y_pred, dtype=float)

    # Sample 350 evenly spaced / reproducible test points for interactive scatter plots in React
    sample_idx = np.random.RandomState(42).choice(len(y_test), size=min(350, len(y_test)), replace=False)
    actual_vs_predicted_points = [
        {
            "actual": round(float(np.asarray(y_test)[i]), 2),
            "predicted": round(float(np.asarray(y_pred)[i]), 2),
            "residual": round(float(residuals[i]), 2),
        }
        for i in sample_idx
    ]

    res_counts, res_edges = np.histogram(residuals, bins=22)
    residual_histogram = [
        {
            "range": f"{int(res_edges[i])} to {int(res_edges[i + 1])}",
            "midpoint": round(float((res_edges[i] + res_edges[i + 1]) / 2), 1),
            "count": int(res_counts[i]),
        }
        for i in range(len(res_counts))
    ]

    # Sample unseen test predictions (first 5 rows from independent test set)
    unseen_samples = []
    for pos in range(min(5, len(X_test))):
        row_dict = X_test.iloc[pos].fillna("Not Applicable").to_dict()
        actual_val = float(y_test.iloc[pos])
        pred_val = float(y_pred[pos])
        unseen_samples.append(
            {
                "sample_index": int(pos + 1),
                "transport": str(row_dict.get("Transport")),
                "vehicle_type": str(row_dict.get("Vehicle Type")),
                "vehicle_distance_km": int(row_dict.get("Vehicle Monthly Distance Km")),
                "diet": str(row_dict.get("Diet")),
                "air_travel": str(row_dict.get("Frequency of Traveling by Air")),
                "heating_source": str(row_dict.get("Heating Energy Source")),
                "actual": round(actual_val, 2),
                "predicted": round(pred_val, 2),
                "absolute_error": round(abs(actual_val - pred_val), 2),
            }
        )

    best_row = comparison_df[comparison_df["Model"] == best_model_name].iloc[0].to_dict()

    return {
        "selected_model": best_model_name,
        "selected_model_metrics": {
            "MAE": round(float(best_row["MAE"]), 4),
            "MSE": round(float(best_row["MSE"]), 4),
            "RMSE": round(float(best_row["RMSE"]), 4),
            "R2": round(float(best_row["R2"]), 4),
            "Train_Time_sec": round(float(best_row["Train_Time_sec"]), 4),
            "Predict_Time_sec": round(float(best_row["Predict_Time_sec"]), 4),
        },
        "metric_definitions": {
            "MAE": "Mean Absolute Error — average absolute difference between actual and predicted CarbonEmission values; lower is better.",
            "MSE": "Mean Squared Error — average squared prediction error, penalizing larger errors more heavily; lower is better.",
            "RMSE": "Root Mean Squared Error — square root of MSE, expressed in the same unit as CarbonEmission; lower is better.",
            "R2": "Coefficient of Determination (R²) — proportion of variance in CarbonEmission explained by the regression model (up to 1.0).",
        },
        "model_comparison": comparison_df.to_dict(orient="records"),
        "tuning_info": tuning_info,
        "cross_validation": cross_validation_info,
        "feature_importance": feature_importance_info,
        "secondary_tree_importance": secondary_tree_importance,
        "linear_baseline": linear_baseline,
        "residual_summary": {
            "mean": round(float(np.mean(residuals)), 3),
            "std": round(float(np.std(residuals)), 3),
            "min": round(float(np.min(residuals)), 2),
            "max": round(float(np.max(residuals)), 2),
        },
        "actual_vs_predicted_points": actual_vs_predicted_points,
        "residual_histogram": residual_histogram,
        "unseen_samples": unseen_samples,
    }
