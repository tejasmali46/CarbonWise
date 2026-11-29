"""Analytics and visualization metadata service backed by real training reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AnalyticsNotAvailableError(RuntimeError):
    """Raised when evaluation_results.json is unavailable."""


class AnalyticsService:
    """Loads and serves persisted ML experiment outputs and generated figures."""

    def __init__(self, reports_dir: Path | None = None) -> None:
        backend_dir = Path(__file__).resolve().parent.parent.parent
        self.reports_dir = reports_dir or (backend_dir / "reports")
        self.eval_path = self.reports_dir / "evaluation_results.json"
        self.classification_path = self.reports_dir / "classification_results.json"
        self.clustering_path = self.reports_dir / "clustering_results.json"
        self.figures_dir = self.reports_dir / "figures"
        self._cache: dict[str, Any] | None = None
        self._classification_cache: dict[str, Any] | None = None
        self._clustering_cache: dict[str, Any] | None = None

    def load(self) -> None:
        if self.eval_path.exists():
            with open(self.eval_path, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
        else:
            self._cache = None

        if self.classification_path.exists():
            with open(self.classification_path, "r", encoding="utf-8") as f:
                self._classification_cache = json.load(f)
        elif self._cache and "classification" in self._cache:
            self._classification_cache = self._cache["classification"]
        else:
            self._classification_cache = None

        if self.clustering_path.exists():
            with open(self.clustering_path, "r", encoding="utf-8") as f:
                self._clustering_cache = json.load(f)
        elif self._cache and "clustering" in self._cache:
            self._clustering_cache = self._cache["clustering"]
        else:
            self._clustering_cache = None

    def get_analytics(self) -> dict[str, Any]:
        if self._cache is None:
            self.load()
        if self._cache is None:
            raise AnalyticsNotAvailableError(
                f"Evaluation report not found at {self.eval_path}. Run ml/train_model.py first."
            )
        return self._cache

    def get_classification_info(self) -> dict[str, Any]:
        if self._classification_cache is None:
            self.load()
        if self._classification_cache is None:
            raise AnalyticsNotAvailableError(
                f"Classification report not found at {self.classification_path}. Run ml/train_model.py first."
            )
        return self._classification_cache

    def get_clustering_info(self) -> dict[str, Any]:
        if self._clustering_cache is None:
            self.load()
        if self._clustering_cache is None:
            raise AnalyticsNotAvailableError(
                f"Clustering report not found at {self.clustering_path}. Run ml/train_model.py first."
            )
        return self._clustering_cache

    def get_model_info(self) -> dict[str, Any]:
        data = self.get_analytics()
        evaluation = data["evaluation"]
        stats = data["dataset_statistics"]
        cls_data = data.get("classification") or self._classification_cache or {}
        clu_data = data.get("clustering") or self._clustering_cache or {}
        return {
            "model_version": data.get("model_version", "2.0.0"),
            "trained_at_utc": data.get("trained_at_utc"),
            "selected_model": evaluation["selected_model"],
            "selected_model_metrics": evaluation["selected_model_metrics"],
            "input_feature_count": len(data.get("input_features", [])),
            "input_features": data.get("input_features", []),
            "valid_categories": data.get("valid_categories", {}),
            "dataset_shape": stats["dataset_shape"],
            "models_evaluated": len(evaluation["model_comparison"]),
            "split_config": data.get("split_config", {}),
            "cross_validation": evaluation["cross_validation"],
            "tuning_info": evaluation["tuning_info"],
            "selected_classifier": cls_data.get("selected_classifier"),
            "classifiers_evaluated": len(cls_data.get("classifier_comparison", [])),
            "clustering_selected_k": clu_data.get("selected_k"),
            "clustering_silhouette": clu_data.get("silhouette_score"),
        }

    def get_visualizations(self) -> list[dict[str, str]]:
        data = self.get_analytics()
        figures = data.get("figures", [])
        return [
            {
                "id": fig["id"],
                "title": fig["title"],
                "filename": fig["filename"],
                "url": f"/api/visualizations/{fig['filename']}",
            }
            for fig in figures
            if (self.figures_dir / fig["filename"]).exists()
        ]
