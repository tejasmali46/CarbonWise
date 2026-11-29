"""End-to-end training script for CarbonWise ML regression, classification, and clustering pipelines."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.classification import train_and_evaluate_classifiers
from ml.clustering import train_and_evaluate_clustering
from ml.eda import compute_dataset_statistics, generate_eda_figures, validate_dataset
from ml.evaluate_model import (
    build_evaluation_payload,
    compute_linear_baseline,
    extract_feature_importance,
    generate_evaluation_figures,
)
from ml.model_comparison import split_dataset, train_and_compare_models
from ml.preprocessing import RAW_INPUT_COLUMNS, TARGET_COLUMN, VALID_CATEGORIES


def run_training_pipeline(
    data_path: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict:
    """Execute complete ML workflow: EDA, 6-model regression, 5-model classification, K-Means clustering."""
    data_path = data_path or (BACKEND_DIR / "data" / "Carbon Emission.csv")
    models_dir = models_dir or (BACKEND_DIR / "models")
    reports_dir = reports_dir or (BACKEND_DIR / "reports")
    figures_dir = reports_dir / "figures"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/8] Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    validate_dataset(df)
    print(f"      Shape: {df.shape} | Duplicates: {df.duplicated().sum()} | Target: {TARGET_COLUMN}")

    print("[2/8] Running statistical analysis & generating EDA figures...")
    dataset_stats = compute_dataset_statistics(df)
    eda_figures = generate_eda_figures(df, figures_dir)
    print(f"      Generated {len(eda_figures)} EDA figures.")

    print("[3/8] Splitting dataset (80% train / 20% test, random_state=42)...")
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.20, random_state=42)
    print(f"      Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    print("[4/8] Training 6 regression models, tuning RF & running 5-fold CV...")
    comparison_bundle = train_and_compare_models(X_train, X_test, y_train, y_test)
    comparison_df = comparison_bundle["comparison_df"]
    best_model_name = comparison_bundle["best_model_name"]
    best_model = comparison_bundle["best_model"]
    best_pred = comparison_bundle["predictions"][best_model_name]

    print("\n--- Regression Model Comparison (Test Set, 6 Models) ---")
    print(comparison_df.to_string(index=False))
    print(f"\nSelected Best Regression Model: {best_model_name}")

    print("[5/8] Extracting regression feature importance & generating evaluation figures...")
    feature_importance_info = extract_feature_importance(
        best_model, best_model_name, X_train, top_n=15, y_train=y_train
    )
    tuned_rf = comparison_bundle["fitted_models"].get("Tuned Random Forest")
    linear_reg = comparison_bundle["fitted_models"].get("Linear Regression")
    secondary_tree_importance = None
    if best_model_name != "Tuned Random Forest" and tuned_rf is not None:
        secondary_tree_importance = extract_feature_importance(
            tuned_rf, "Tuned Random Forest", X_train, top_n=15
        )
    elif best_model_name != "Linear Regression" and linear_reg is not None:
        secondary_tree_importance = extract_feature_importance(
            linear_reg, "Linear Regression", X_train, top_n=15
        )
    linear_baseline = compute_linear_baseline(best_model, X_train, y_train)

    eval_figures = generate_evaluation_figures(
        comparison_df=comparison_df,
        y_test=y_test,
        y_pred=best_pred,
        best_model_name=best_model_name,
        feature_importance_info=feature_importance_info,
        figures_dir=figures_dir,
    )

    eval_payload = build_evaluation_payload(
        X_test=X_test,
        y_test=y_test,
        y_pred=best_pred,
        best_model=best_model,
        best_model_name=best_model_name,
        comparison_df=comparison_df,
        tuning_info=comparison_bundle["tuning_info"],
        cross_validation_info=comparison_bundle["cross_validation"],
        feature_importance_info=feature_importance_info,
        secondary_tree_importance=secondary_tree_importance,
        linear_baseline=linear_baseline,
    )

    print("[6/8] Training 5 emission classifiers using training-only percentile thresholds...")
    cls_bundle = train_and_evaluate_classifiers(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        figures_dir=figures_dir,
    )
    print("\n--- Classification Model Comparison (Test Set, 5 Models) ---")
    print(cls_bundle["comparison_df"].to_string(index=False))
    print(f"\nSelected Best Classifier (by Macro F1): {cls_bundle['best_classifier_name']}")

    print("[7/8] Training unsupervised K-Means lifestyle clustering (K=2..8, PCA 2D, dynamic naming)...")
    clu_bundle = train_and_evaluate_clustering(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        figures_dir=figures_dir,
    )
    print(f"      Selected K: {clu_bundle['selected_k']} | Train Silhouette: {clu_bundle['report']['silhouette_score']} | Test Silhouette: {clu_bundle['report']['test_silhouette_score']}")
    for prof in clu_bundle["report"]["cluster_profiles"]:
        print(
            f"      Cluster {prof['cluster_id']}: {prof['cluster_name']} | "
            f"{prof['population_percentage']}% | Mean CarbonEmission={prof['mean_emission']}"
        )

    all_figures = eda_figures + eval_figures + cls_bundle["figures"] + clu_bundle["figures"]

    all_results = {
        "model_version": "2.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_config": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "test_ratio": 0.20,
            "random_state": 42,
        },
        "input_features": RAW_INPUT_COLUMNS,
        "valid_categories": VALID_CATEGORIES,
        "dataset_statistics": dataset_stats,
        "evaluation": eval_payload,
        "classification": cls_bundle["report"],
        "clustering": clu_bundle["report"],
        "figures": all_figures,
    }

    print("[8/8] Saving all serialized models and JSON/CSV evaluation reports...")
    joblib.dump(best_model, models_dir / "best_model.joblib")
    joblib.dump(cls_bundle["best_classifier"], models_dir / "best_classifier.joblib")
    joblib.dump(clu_bundle["kmeans_model"], models_dir / "kmeans_model.joblib")
    joblib.dump(clu_bundle["cluster_preprocessor"], models_dir / "kmeans_preprocessor.joblib")
    joblib.dump(clu_bundle["pca_transformer"], models_dir / "pca_transformer.joblib")

    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    cls_bundle["comparison_df"].to_csv(reports_dir / "classification_comparison.csv", index=False)

    with open(reports_dir / "classification_results.json", "w", encoding="utf-8") as f:
        json.dump(cls_bundle["report"], f, indent=2)

    with open(reports_dir / "clustering_results.json", "w", encoding="utf-8") as f:
        json.dump(clu_bundle["report"], f, indent=2)

    with open(reports_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"      Saved models in: {models_dir}")
    print(f"      Saved reports in: {reports_dir}")
    print(f"      Total figures saved: {len(all_results['figures'])}")
    return all_results


if __name__ == "__main__":
    run_training_pipeline()
