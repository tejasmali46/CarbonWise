"""Unit and integration tests for the CarbonWise Machine Learning pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.classification import CLASS_LABELS, categorize_emissions, compute_percentile_thresholds
from ml.eda import compute_dataset_statistics, validate_dataset
from ml.model_comparison import split_dataset
from ml.preprocessing import (
    COOKING_ITEMS,
    RAW_INPUT_COLUMNS,
    RECYCLING_ITEMS,
    TARGET_COLUMN,
    CarbonFeatureEngineer,
    build_preprocessor,
    safe_parse_list,
)


def test_dataset_schema_and_dimensions() -> None:
    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv")
    assert df.shape == (10000, 20)
    validate_dataset(df)
    assert df.duplicated().sum() == 0
    assert int(df["Vehicle Type"].isna().sum()) == 6721
    assert TARGET_COLUMN in df.columns


def test_safe_list_parser_and_feature_engineering() -> None:
    assert safe_parse_list("['Paper', 'Glass']") == ["Paper", "Glass"]
    assert safe_parse_list("[]") == []
    assert safe_parse_list(["Stove", "Oven"]) == ["Stove", "Oven"]

    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv").head(20)
    engineer = CarbonFeatureEngineer()
    transformed = engineer.fit_transform(df[RAW_INPUT_COLUMNS])
    assert int(transformed["Vehicle Type"].isna().sum()) == 0
    assert "Not Applicable" in set(transformed["Vehicle Type"])
    for item in RECYCLING_ITEMS:
        assert f"recycle_{item}" in transformed.columns
        assert set(transformed[f"recycle_{item}"].unique()).issubset({0, 1})
    for item in COOKING_ITEMS:
        assert f"cook_{item}" in transformed.columns
        assert set(transformed[f"cook_{item}"].unique()).issubset({0, 1})


def test_preprocessor_no_nans_and_split() -> None:
    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv")
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.20, random_state=42)
    assert len(X_train) == 8000
    assert len(X_test) == 2000
    pre = build_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_te = pre.transform(X_test)
    assert X_tr.shape[0] == 8000
    assert X_te.shape[0] == 2000
    assert X_tr.shape[1] == X_te.shape[1]


def test_saved_model_loading_and_prediction() -> None:
    model_path = BACKEND_DIR / "models" / "best_model.joblib"
    eval_path = BACKEND_DIR / "reports" / "evaluation_results.json"
    comparison_path = BACKEND_DIR / "reports" / "model_comparison.csv"
    figures_dir = BACKEND_DIR / "reports" / "figures"

    assert model_path.exists()
    assert eval_path.exists()
    assert comparison_path.exists()
    assert len(list(figures_dir.glob("*.png"))) >= 12

    pipeline = joblib.load(model_path)
    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv")
    _, X_test, _, _ = split_dataset(df, test_size=0.20, random_state=42)
    preds = pipeline.predict(X_test.head(5))
    assert len(preds) == 5
    assert all(p > 0 for p in preds)

    with open(eval_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    models = report["evaluation"]["model_comparison"]
    assert len(models) == 6
    expected_reg = {
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Extra Trees",
        "KNN Regressor",
        "Tuned Random Forest",
    }
    assert expected_reg == {m["Model"] for m in models}
    assert report["evaluation"]["selected_model"] == models[0]["Model"]
    assert report["evaluation"]["cross_validation"]["n_splits"] == 5
    assert report["evaluation"]["tuning_info"]["best_params"]
    stats = compute_dataset_statistics(df)
    assert stats["dataset_shape"]["rows"] == 10000


def test_classification_artifacts_thresholds_and_inference() -> None:
    cls_model_path = BACKEND_DIR / "models" / "best_classifier.joblib"
    cls_report_path = BACKEND_DIR / "reports" / "classification_results.json"
    cls_csv_path = BACKEND_DIR / "reports" / "classification_comparison.csv"

    assert cls_model_path.exists()
    assert cls_report_path.exists()
    assert cls_csv_path.exists()

    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv")
    _, X_test, y_train, y_test = split_dataset(df, test_size=0.20, random_state=42)

    # Thresholds must be computed strictly from y_train (33rd / 67th percentiles)
    expected_thresh = compute_percentile_thresholds(y_train)
    with open(cls_report_path, "r", encoding="utf-8") as f:
        cls_report = json.load(f)

    assert cls_report["thresholds"]["low_max"] == expected_thresh["low_max"]
    assert cls_report["thresholds"]["moderate_max"] == expected_thresh["moderate_max"]
    assert len(cls_report["classifier_comparison"]) == 5

    cm = cls_report["confusion_matrix"]["matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)
    assert sum(sum(row) for row in cm) == len(y_test)

    classifier = joblib.load(cls_model_path)
    sample_preds = classifier.predict(X_test.head(10))
    assert all(str(p) in CLASS_LABELS for p in sample_preds)

    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(X_test.head(10))
        assert probs.shape == (10, 3)
        assert all(abs(float(row.sum()) - 1.0) < 1e-4 for row in probs)

    # Transforming test targets using training thresholds preserves exact tier consistency
    y_test_cat = categorize_emissions(
        y_test, cls_report["thresholds"]["low_max"], cls_report["thresholds"]["moderate_max"]
    )
    assert set(y_test_cat.unique()).issubset(set(CLASS_LABELS))


def test_clustering_artifacts_pca_and_dynamic_profiles() -> None:
    km_path = BACKEND_DIR / "models" / "kmeans_model.joblib"
    km_prep_path = BACKEND_DIR / "models" / "kmeans_preprocessor.joblib"
    pca_path = BACKEND_DIR / "models" / "pca_transformer.joblib"
    clu_report_path = BACKEND_DIR / "reports" / "clustering_results.json"

    assert km_path.exists()
    assert km_prep_path.exists()
    assert pca_path.exists()
    assert clu_report_path.exists()

    with open(clu_report_path, "r", encoding="utf-8") as f:
        clu_report = json.load(f)

    assert clu_report["target_excluded"] is True
    assert clu_report["input_features_count"] == 19
    assert [item["k"] for item in clu_report["k_evaluation"]] == list(range(2, 9))
    assert -1.0 <= clu_report["silhouette_score"] <= 1.0

    selected_k = clu_report["selected_k"]
    profiles = clu_report["cluster_profiles"]
    assert len(profiles) == selected_k
    total_pct = sum(p["population_percentage"] for p in profiles)
    assert abs(total_pct - 100.0) < 0.2
    for prof in profiles:
        assert prof["cluster_name"]
        assert not prof["cluster_name"].startswith("Cluster ")
        assert prof["description"]
        assert prof["mean_emission"] > 0

    df = pd.read_csv(BACKEND_DIR / "data" / "Carbon Emission.csv")
    _, X_test, _, _ = split_dataset(df, test_size=0.20, random_state=42)
    assert TARGET_COLUMN not in X_test.columns

    prep = joblib.load(km_prep_path)
    km = joblib.load(km_path)
    pca = joblib.load(pca_path)

    X_scaled = prep.transform(X_test.head(12))
    cluster_ids = km.predict(X_scaled)
    pca_coords = pca.transform(X_scaled)
    assert len(cluster_ids) == 12
    assert all(0 <= int(cid) < selected_k for cid in cluster_ids)
    assert pca_coords.shape == (12, 2)
