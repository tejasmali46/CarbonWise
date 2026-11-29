"""Model training, hyperparameter tuning, and 5-fold cross-validation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from ml.preprocessing import RAW_INPUT_COLUMNS, TARGET_COLUMN, build_preprocessor


def split_dataset(
    df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform reproducible 80/20 train-test split."""
    X = df[RAW_INPUT_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def evaluate_predictions(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics MAE, MSE, RMSE, and R2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _make_base_pipeline(estimator: Any) -> Pipeline:
    """Wrap an estimator in a fresh leak-free preprocessing pipeline."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def train_and_compare_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Train all six regression models, tune Random Forest, and run 5-fold CV."""
    base_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=18, min_samples_leaf=2, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_features=0.8, n_jobs=-1, random_state=42
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=180, max_features=0.8, n_jobs=-1, random_state=42
        ),
        "KNN Regressor": KNeighborsRegressor(
            n_neighbors=7, weights="distance", p=2, n_jobs=-1
        ),
    }

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in base_models.items():
        print(f"      -> Fitting {name}...", flush=True)
        pipe = _make_base_pipeline(estimator)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred = pipe.predict(X_test)
        predict_time = time.perf_counter() - t1

        metrics = evaluate_predictions(y_test, pred)
        fitted_models[name] = pipe
        predictions[name] = pred
        results.append(
            {
                "Model": name,
                **metrics,
                "Train_Time_sec": round(train_time, 4),
                "Predict_Time_sec": round(predict_time, 4),
            }
        )

    # Hyperparameter tuning for Random Forest using GridSearchCV (3-fold CV on training split)
    print("      -> Tuning Random Forest (GridSearchCV 3-fold)...", flush=True)
    rf_pipe = _make_base_pipeline(RandomForestRegressor(random_state=42, n_jobs=-1))
    param_grid = {
        "model__n_estimators": [100, 160],
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 2],
    }
    t0 = time.perf_counter()
    search = GridSearchCV(
        rf_pipe,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    tune_time = time.perf_counter() - t0

    tuned_rf: Pipeline = search.best_estimator_
    t1 = time.perf_counter()
    tuned_pred = tuned_rf.predict(X_test)
    tuned_predict_time = time.perf_counter() - t1

    tuned_metrics = evaluate_predictions(y_test, tuned_pred)
    fitted_models["Tuned Random Forest"] = tuned_rf
    predictions["Tuned Random Forest"] = tuned_pred
    results.append(
        {
            "Model": "Tuned Random Forest",
            **tuned_metrics,
            "Train_Time_sec": round(tune_time, 4),
            "Predict_Time_sec": round(tuned_predict_time, 4),
        }
    )

    comparison_df = (
        pd.DataFrame(results).sort_values(["R2", "RMSE"], ascending=[False, True]).reset_index(drop=True)
    )
    best_model_name = str(comparison_df.loc[0, "Model"])
    best_model = fitted_models[best_model_name]

    # 5-fold cross-validation on training set for the selected best model
    print(f"      -> Running 5-fold CV for best model ({best_model_name})...", flush=True)
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        best_model,
        X_train,
        y_train,
        cv=kfold,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
        },
        n_jobs=-1,
    )
    mean_cv_r2 = float(cv_scores["test_r2"].mean())
    std_cv_r2 = float(cv_scores["test_r2"].std())
    mean_cv_mae = float(-cv_scores["test_mae"].mean())
    std_cv_mae = float(cv_scores["test_mae"].std())
    mean_cv_rmse = float(-cv_scores["test_rmse"].mean())
    std_cv_rmse = float(cv_scores["test_rmse"].std())

    consistency_remark = (
        f"Across 5 folds, {best_model_name} achieved mean R² = {mean_cv_r2:.4f} "
        f"(std = {std_cv_r2:.4f}), mean RMSE = {mean_cv_rmse:.2f} (std = {std_cv_rmse:.2f}), "
        f"and mean MAE = {mean_cv_mae:.2f} (std = {std_cv_mae:.2f}). "
        + (
            "The very low standard deviation across folds indicates high generalization stability with minimal variance."
            if std_cv_r2 < 0.01
            else "Moderate variance across folds suggests some sensitivity to fold composition."
        )
    )

    tuning_info = {
        "algorithm": "Random Forest Regressor",
        "cv_folds": 3,
        "candidate_count": 8,
        "total_fits": 24,
        "param_grid": {
            "n_estimators": [100, 160],
            "max_depth": [None, 20],
            "min_samples_leaf": [1, 2],
        },
        "best_params": {
            k.replace("model__", ""): v for k, v in search.best_params_.items()
        },
        "best_cv_r2": round(float(search.best_score_), 4),
        "test_metrics": tuned_metrics,
    }

    cross_validation_info = {
        "model": best_model_name,
        "n_splits": 5,
        "fold_r2_scores": [round(float(x), 4) for x in cv_scores["test_r2"]],
        "mean_r2": round(mean_cv_r2, 4),
        "std_r2": round(std_cv_r2, 4),
        "mean_mae": round(mean_cv_mae, 4),
        "std_mae": round(std_cv_mae, 4),
        "mean_rmse": round(mean_cv_rmse, 4),
        "std_rmse": round(std_cv_rmse, 4),
        "remarks": consistency_remark,
    }

    return {
        "comparison_df": comparison_df,
        "fitted_models": fitted_models,
        "predictions": predictions,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "tuning_info": tuning_info,
        "cross_validation": cross_validation_info,
    }
