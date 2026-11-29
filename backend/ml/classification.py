"""Independent supervised emission classification pipeline, evaluation, and plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml.eda import _configure_plot_style
from ml.preprocessing import build_preprocessor

CLASS_LABELS = ["Low Emission", "Moderate Emission", "High Emission"]


def compute_percentile_thresholds(y_train: pd.Series | np.ndarray) -> dict[str, Any]:
    """Compute 33rd and 67th percentile thresholds exclusively from training target values."""
    arr = np.asarray(y_train, dtype=float)
    low_max = round(float(np.percentile(arr, 33)), 4)
    moderate_max = round(float(np.percentile(arr, 67)), 4)
    return {
        "low_max": low_max,
        "moderate_max": moderate_max,
        "lower_percentile": 33,
        "upper_percentile": 67,
        "computed_on": "training_split_only",
        "note": (
            f"Derived solely from the 80% training split (33rd percentile = {low_max:.2f}, "
            f"67th percentile = {moderate_max:.2f}). These boundaries are dataset-relative "
            "categories, not scientifically certified universal carbon thresholds."
        ),
    }


def categorize_emissions(
    y_values: pd.Series | np.ndarray, low_max: float, moderate_max: float
) -> pd.Series:
    """Map continuous CarbonEmission values into EmissionCategory using training thresholds."""
    arr = np.asarray(y_values, dtype=float)
    labels = np.where(
        arr <= low_max,
        "Low Emission",
        np.where(arr <= moderate_max, "Moderate Emission", "High Emission"),
    )
    return pd.Series(labels, name="EmissionCategory")


def _distribution_counts(y_cat: pd.Series) -> list[dict[str, Any]]:
    total = max(1, len(y_cat))
    counts = y_cat.value_counts().to_dict()
    return [
        {
            "category": label,
            "count": int(counts.get(label, 0)),
            "percentage": round((int(counts.get(label, 0)) / total) * 100.0, 2),
        }
        for label in CLASS_LABELS
    ]


def generate_classification_figures(
    comparison_df: pd.DataFrame,
    cm: list[list[int]],
    best_classifier_name: str,
    figures_dir: Path,
) -> list[dict[str, str]]:
    """Save classification comparison and confusion matrix charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved: list[dict[str, str]] = []

    plot_df = comparison_df.sort_values("Macro_F1", ascending=False)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    melted = plot_df.melt(
        id_vars=["Model"],
        value_vars=["Macro_F1", "Accuracy", "Weighted_F1"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(
        data=melted,
        x="Model",
        y="Score",
        hue="Metric",
        palette={"Macro_F1": "#16C784", "Accuracy": "#54D6E8", "Weighted_F1": "#B8F36B"},
        ax=ax,
    )
    ax.set_ylim(max(0.0, float(melted["Score"].min()) - 0.1), 1.0)
    ax.set_title("Emission Classifier Comparison (Higher is Better)", pad=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(facecolor="#101B24", edgecolor="#243647")
    fig.tight_layout()
    p1 = figures_dir / "classifier_comparison_f1.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(
        {
            "id": "classifier_comparison_f1",
            "title": "Emission Classifier Comparison (Macro F1 & Accuracy)",
            "filename": p1.name,
        }
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    cm_arr = np.asarray(cm, dtype=int)
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Low", "Moderate", "High"],
        yticklabels=["Low", "Moderate", "High"],
        cbar=True,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix: {best_classifier_name}", pad=12, fontweight="bold")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category (Training Thresholds)")
    fig.tight_layout()
    p2 = figures_dir / "classification_confusion_matrix.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(
        {
            "id": "classification_confusion_matrix",
            "title": f"Classification Confusion Matrix ({best_classifier_name})",
            "filename": p2.name,
        }
    )

    return saved


def train_and_evaluate_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    figures_dir: Path,
) -> dict[str, Any]:
    """Train 5 independent classifiers using training-only percentile category thresholds."""
    thresholds = compute_percentile_thresholds(y_train)
    y_cls_train = categorize_emissions(y_train, thresholds["low_max"], thresholds["moderate_max"])
    y_cls_test = categorize_emissions(y_test, thresholds["low_max"], thresholds["moderate_max"])

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1200, random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=16, min_samples_leaf=3, random_state=42
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=180, max_features="sqrt", n_jobs=-1, random_state=42
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=3, random_state=42
        ),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=-1),
    }

    results: list[dict[str, Any]] = []
    fitted_classifiers: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in classifiers.items():
        print(f"      -> Fitting classifier: {name}...", flush=True)
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_cls_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred = pipe.predict(X_test)
        predict_time = time.perf_counter() - t1

        acc = float(accuracy_score(y_cls_test, pred))
        m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
            y_cls_test, pred, labels=CLASS_LABELS, average="macro", zero_division=0
        )
        w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
            y_cls_test, pred, labels=CLASS_LABELS, average="weighted", zero_division=0
        )

        fitted_classifiers[name] = pipe
        predictions[name] = pred
        results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Macro_Precision": round(float(m_prec), 4),
                "Macro_Recall": round(float(m_rec), 4),
                "Macro_F1": round(float(m_f1), 4),
                "Weighted_Precision": round(float(w_prec), 4),
                "Weighted_Recall": round(float(w_rec), 4),
                "Weighted_F1": round(float(w_f1), 4),
                "Train_Time_sec": round(train_time, 4),
                "Predict_Time_sec": round(predict_time, 4),
            }
        )

    comparison_df = (
        pd.DataFrame(results)
        .sort_values(["Macro_F1", "Accuracy"], ascending=[False, False])
        .reset_index(drop=True)
    )
    best_name = str(comparison_df.loc[0, "Model"])
    best_pipeline = fitted_classifiers[best_name]
    best_pred = predictions[best_name]
    best_row = comparison_df.loc[0].to_dict()

    cm = confusion_matrix(y_cls_test, best_pred, labels=CLASS_LABELS).tolist()
    raw_report = classification_report(
        y_cls_test, best_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )

    formatted_report = {
        key: {
            "precision": round(float(val["precision"]), 4),
            "recall": round(float(val["recall"]), 4),
            "f1_score": round(float(val["f1-score"]), 4),
            "support": int(val["support"]),
        }
        if isinstance(val, dict)
        else round(float(val), 4)
        for key, val in raw_report.items()
    }

    # Stratified 5-fold CV on training split only for best classifier stability
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        best_pipeline,
        X_train,
        y_cls_train,
        cv=skf,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        n_jobs=1,
    )
    mean_cv_f1 = float(cv_scores["test_macro_f1"].mean())
    std_cv_f1 = float(cv_scores["test_macro_f1"].std())
    mean_cv_acc = float(cv_scores["test_accuracy"].mean())
    std_cv_acc = float(cv_scores["test_accuracy"].std())

    figures = generate_classification_figures(comparison_df, cm, best_name, figures_dir)

    report_payload = {
        "class_labels": CLASS_LABELS,
        "thresholds": thresholds,
        "selection_criterion": "Macro F1-score on independent 20% test split (tie-breaker: Accuracy)",
        "selected_classifier": best_name,
        "selected_metrics": {
            "Accuracy": round(float(best_row["Accuracy"]), 4),
            "Macro_Precision": round(float(best_row["Macro_Precision"]), 4),
            "Macro_Recall": round(float(best_row["Macro_Recall"]), 4),
            "Macro_F1": round(float(best_row["Macro_F1"]), 4),
            "Weighted_Precision": round(float(best_row["Weighted_Precision"]), 4),
            "Weighted_Recall": round(float(best_row["Weighted_Recall"]), 4),
            "Weighted_F1": round(float(best_row["Weighted_F1"]), 4),
            "Train_Time_sec": round(float(best_row["Train_Time_sec"]), 4),
            "Predict_Time_sec": round(float(best_row["Predict_Time_sec"]), 4),
        },
        "supports_probabilities": hasattr(best_pipeline, "predict_proba"),
        "classifier_comparison": comparison_df.to_dict(orient="records"),
        "confusion_matrix": {
            "labels": CLASS_LABELS,
            "matrix": cm,
        },
        "classification_report": formatted_report,
        "train_distribution": _distribution_counts(y_cls_train),
        "test_distribution": _distribution_counts(y_cls_test),
        "cross_validation": {
            "method": "Stratified 5-Fold Cross-Validation (Training Split)",
            "model": best_name,
            "n_splits": 5,
            "fold_macro_f1_scores": [round(float(x), 4) for x in cv_scores["test_macro_f1"]],
            "mean_macro_f1": round(mean_cv_f1, 4),
            "std_macro_f1": round(std_cv_f1, 4),
            "mean_accuracy": round(mean_cv_acc, 4),
            "std_accuracy": round(std_cv_acc, 4),
            "remarks": (
                f"Across 5 stratified training folds, {best_name} achieved mean Macro F1 = {mean_cv_f1:.4f} "
                f"(std = {std_cv_f1:.4f}) and mean Accuracy = {mean_cv_acc:.4f} (std = {std_cv_acc:.4f})."
            ),
        },
        "limitation_note": (
            ""
        ),
    }

    return {
        "best_classifier_name": best_name,
        "best_classifier": best_pipeline,
        "comparison_df": comparison_df,
        "report": report_payload,
        "figures": figures,
    }
