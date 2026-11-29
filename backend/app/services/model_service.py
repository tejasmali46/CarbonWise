"""Model loading, inference, dataset reference context, and linear contribution service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.schemas.prediction_schema import (
    CarbonPredictionRequest,
    ClassificationPrediction,
    ClusteringPrediction,
    DatasetReferenceContext,
    FeatureContributionItem,
    PredictionResponse,
    RegressionSummary,
)
from ml.preprocessing import RAW_INPUT_COLUMNS, TARGET_COLUMN


class ModelUnavailableError(RuntimeError):
    """Raised when the serialized ML model artifact cannot be loaded."""


class ModelService:
    """Manages lifecycle and inference of regression, classification, and clustering pipelines."""

    def __init__(
        self,
        model_path: Path | None = None,
        eval_path: Path | None = None,
        data_path: Path | None = None,
        classifier_path: Path | None = None,
        classification_eval_path: Path | None = None,
        kmeans_path: Path | None = None,
        kmeans_preprocessor_path: Path | None = None,
        pca_path: Path | None = None,
        clustering_eval_path: Path | None = None,
    ) -> None:
        backend_dir = Path(__file__).resolve().parent.parent.parent
        self.model_path = model_path or (backend_dir / "models" / "best_model.joblib")
        self.eval_path = eval_path or (backend_dir / "reports" / "evaluation_results.json")
        self.data_path = data_path or (backend_dir / "data" / "Carbon Emission.csv")

        self.classifier_path = classifier_path or (backend_dir / "models" / "best_classifier.joblib")
        self.classification_eval_path = classification_eval_path or (
            backend_dir / "reports" / "classification_results.json"
        )
        self.kmeans_path = kmeans_path or (backend_dir / "models" / "kmeans_model.joblib")
        self.kmeans_preprocessor_path = kmeans_preprocessor_path or (
            backend_dir / "models" / "kmeans_preprocessor.joblib"
        )
        self.pca_path = pca_path or (backend_dir / "models" / "pca_transformer.joblib")
        self.clustering_eval_path = clustering_eval_path or (
            backend_dir / "reports" / "clustering_results.json"
        )

        self.pipeline: Any | None = None
        self.classifier_pipeline: Any | None = None
        self.kmeans_model: Any | None = None
        self.kmeans_preprocessor: Any | None = None
        self.pca_transformer: Any | None = None

        self.metadata: dict[str, Any] = {}
        self.classification_meta: dict[str, Any] = {}
        self.clustering_meta: dict[str, Any] = {}
        self.sorted_targets: np.ndarray | None = None
        self.load_error: str | None = None

    def load(self) -> None:
        """Load saved joblib pipelines, evaluation metadata, and dataset target vector."""
        self.pipeline = None
        self.classifier_pipeline = None
        self.kmeans_model = None
        self.kmeans_preprocessor = None
        self.pca_transformer = None
        self.classification_meta = {}
        self.clustering_meta = {}
        self.load_error = None

        if not self.model_path.exists():
            self.load_error = f"Model artifact not found at {self.model_path}"
            return

        try:
            self.pipeline = joblib.load(self.model_path)
        except Exception as exc:  # pragma: no cover - defensive load guard
            self.load_error = f"Failed to load model artifact: {exc}"
            self.pipeline = None
            return

        if self.eval_path.exists():
            with open(self.eval_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        if self.classifier_path.exists():
            try:
                self.classifier_pipeline = joblib.load(self.classifier_path)
            except Exception:  # pragma: no cover - defensive guard
                self.classifier_pipeline = None

        if self.classification_eval_path.exists():
            with open(self.classification_eval_path, "r", encoding="utf-8") as f:
                self.classification_meta = json.load(f)
        elif "classification" in self.metadata:
            self.classification_meta = self.metadata["classification"]

        if self.kmeans_path.exists() and self.kmeans_preprocessor_path.exists():
            try:
                self.kmeans_model = joblib.load(self.kmeans_path)
                self.kmeans_preprocessor = joblib.load(self.kmeans_preprocessor_path)
                if self.pca_path.exists():
                    self.pca_transformer = joblib.load(self.pca_path)
            except Exception:  # pragma: no cover - defensive guard
                self.kmeans_model = None
                self.kmeans_preprocessor = None
                self.pca_transformer = None

        if self.clustering_eval_path.exists():
            with open(self.clustering_eval_path, "r", encoding="utf-8") as f:
                self.clustering_meta = json.load(f)
        elif "clustering" in self.metadata:
            self.clustering_meta = self.metadata["clustering"]

        if self.data_path.exists():
            try:
                target_series = pd.read_csv(self.data_path, usecols=[TARGET_COLUMN])[TARGET_COLUMN]
                self.sorted_targets = np.sort(target_series.to_numpy(dtype=float))
            except Exception:
                self.sorted_targets = None

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    @property
    def classifier_ready(self) -> bool:
        return self.classifier_pipeline is not None

    @property
    def clustering_ready(self) -> bool:
        return self.kmeans_model is not None and self.kmeans_preprocessor is not None

    def ensure_ready(self) -> None:
        if not self.is_ready:
            raise ModelUnavailableError(self.load_error or "ML model pipeline is not loaded.")

    def _compute_contributions(
        self, input_df: pd.DataFrame, payload: CarbonPredictionRequest
    ) -> tuple[str, str, list[FeatureContributionItem]]:
        """Compute exact model-supported feature contributions when the selected model is linear."""
        self.ensure_ready()
        assert self.pipeline is not None

        model = self.pipeline.named_steps.get("model") if hasattr(self.pipeline, "named_steps") else None
        pre = self.pipeline.named_steps.get("preprocess") if hasattr(self.pipeline, "named_steps") else None
        linear_baseline = self.metadata.get("evaluation", {}).get("linear_baseline")

        if model is not None and pre is not None and hasattr(model, "coef_") and linear_baseline:
            transformed = pre.transform(input_df)[0]
            mean_vec = np.asarray(linear_baseline["train_mean_transformed"], dtype=float)
            coefs = np.asarray(model.coef_, dtype=float)
            source_features: list[str] = linear_baseline["source_features"]

            # Exact mathematical decomposition: sum_j coef_j * (x_j - mean_j) = y_hat - train_mean_y
            deltas = coefs * (transformed - mean_vec)
            grouped: dict[str, float] = {col: 0.0 for col in RAW_INPUT_COLUMNS}
            for src, delta in zip(source_features, deltas):
                grouped[src] = grouped.get(src, 0.0) + float(delta)

            row_map = payload.to_model_row()
            items: list[FeatureContributionItem] = []
            for col in RAW_INPUT_COLUMNS:
                val = round(grouped[col], 2)
                direction = "increases" if val > 0.5 else ("decreases" if val < -0.5 else "neutral")
                items.append(
                    FeatureContributionItem(
                        feature=col,
                        submitted_value=str(row_map[col]),
                        contribution=val,
                        direction=direction,
                    )
                )

            items.sort(key=lambda item: abs(item.contribution), reverse=True)
            return (
                "exact_linear_decomposition",
                (
                    "Exact additive contribution of each input relative to the training dataset mean "
                    f"({linear_baseline['train_mean_target']:.1f}) based on fitted Linear Regression coefficients. "
                    "Positive values shift the estimate above the dataset mean; negative values shift it below. "
                    "Reflects model structure, not proven causation."
                ),
                items,
            )

        # Fallback to the winning model's real fitted feature importance aggregated by 19 raw input columns
        feat_info = self.metadata.get("evaluation", {}).get("feature_importance", {})
        all_feats = feat_info.get("all_features") or feat_info.get("top_features") or []
        if all_feats:
            grouped_imp: dict[str, float] = {col: 0.0 for col in RAW_INPUT_COLUMNS}
            for entry in all_feats:
                src = entry.get("source_feature")
                if src in grouped_imp:
                    val = entry.get("importance")
                    if val is None:
                        val = entry.get("abs_importance", 0.0)
                    grouped_imp[src] += float(val)
            total_imp = sum(grouped_imp.values()) or 1.0
            row_map = payload.to_model_row()
            items = [
                FeatureContributionItem(
                    feature=col,
                    submitted_value=str(row_map[col]),
                    contribution=round((grouped_imp[col] / total_imp) * 100.0, 2),
                    direction="increases" if (grouped_imp[col] / total_imp) > 0.05 else "neutral",
                )
                for col in RAW_INPUT_COLUMNS
            ]
            items.sort(key=lambda item: abs(item.contribution), reverse=True)
            sel_name = feat_info.get("model_name", "Selected Model")
            return (
                "model_feature_importance_share",
                (
                    f"Relative split/permutation feature importance (% weight across {sel_name}) paired with your submitted "
                    "values. Non-linear ensembles do not produce signed additive per-feature offsets."
                ),
                items,
            )

        return (
            "unavailable",
            "Individual feature contributions are unavailable for the currently loaded model type.",
            [],
        )

    def _build_dataset_reference(self, predicted_value: float) -> DatasetReferenceContext:
        stats = self.metadata.get("dataset_statistics", {}).get("target_stats", {})
        ds_mean = float(stats.get("mean", 2269.15))
        ds_median = float(stats.get("median", 2080.0))
        ds_min = float(stats.get("min", 306.0))
        ds_max = float(stats.get("max", 8377.0))
        ds_q1 = float(stats.get("q1", 1538.0))
        ds_q3 = float(stats.get("q3", 2768.0))

        if self.sorted_targets is not None and len(self.sorted_targets) > 0:
            rank = float(np.searchsorted(self.sorted_targets, predicted_value, side="right"))
            percentile = round((rank / len(self.sorted_targets)) * 100.0, 1)
        else:
            percentile = 50.0

        return DatasetReferenceContext(
            dataset_mean=round(ds_mean, 2),
            dataset_median=round(ds_median, 2),
            dataset_min=round(ds_min, 2),
            dataset_max=round(ds_max, 2),
            dataset_q1=round(ds_q1, 2),
            dataset_q3=round(ds_q3, 2),
            difference_from_dataset_mean=round(predicted_value - ds_mean, 2),
            percentile_in_dataset=percentile,
            note=(
                "Comparison values reflect the 10,000-record assignment dataset distribution as a reference "
                "context only—not a national or personal population standard."
            ),
        )

    @staticmethod
    def _build_recommendations(payload: CarbonPredictionRequest) -> list[str]:
        tips: list[str] = []
        if payload.transport == "private" and payload.vehicle_type in {"petrol", "diesel", "lpg"}:
            if payload.vehicle_monthly_distance_km > 1500:
                tips.append(
                    "Combining high monthly private-vehicle distance with public transit, carpooling, or trip chaining can meaningfully reduce transport-related emissions."
                )
            else:
                tips.append(
                    "Transitioning shorter private vehicle trips to public transit, walking, cycling, or hybrid/electric vehicles is associated with lower model estimates."
                )
        if payload.frequency_of_traveling_by_air in {"frequently", "very frequently"}:
            tips.append(
                "Frequent air travel is one of the strongest upward drivers in the model; consolidating trips or choosing rail for shorter routes reduces travel impact."
            )
        if payload.heating_energy_source in {"coal", "wood"}:
            tips.append(
                "In the training data, coal and wood heating are associated with higher emissions than electricity or cleaner heating alternatives where accessible."
            )
        if payload.energy_efficiency in {"No", "Sometimes"}:
            tips.append(
                "Adopting energy-efficient appliances and household conservation practices can help lower ongoing household energy demand."
            )
        if len(payload.recycling) < 2:
            tips.append(
                "Expanding household recycling across paper, plastic, glass, and metal supports circular waste management."
            )
        if payload.how_many_new_clothes_monthly > 15:
            tips.append(
                "Reducing monthly fast-fashion purchases and choosing durable or secondhand garments helps lower consumption-related footprint."
            )
        if payload.diet == "omnivore":
            tips.append(
                "Incorporating more plant-forward meals during the week is associated with slightly lower average emissions in the dataset."
            )
        if not tips:
            tips.append(
                "Your submitted habits already incorporate several lower-emission choices such as non-private or electric transit, lower air travel, and active recycling."
            )
        return tips[:5]

    def _predict_classification(
        self, input_df: pd.DataFrame, predicted_value: float
    ) -> ClassificationPrediction | None:
        """Run independent emission classifier on raw input features and compare with regression tier."""
        if not self.classifier_ready:
            return None
        assert self.classifier_pipeline is not None

        pred_category = str(self.classifier_pipeline.predict(input_df)[0])
        probabilities: dict[str, float] | None = None
        if hasattr(self.classifier_pipeline, "predict_proba"):
            raw_probs = self.classifier_pipeline.predict_proba(input_df)[0]
            classes = [str(c) for c in self.classifier_pipeline.classes_]
            class_map = {cls_name: round(float(prob), 4) for cls_name, prob in zip(classes, raw_probs)}
            ordered_labels = self.classification_meta.get(
                "class_labels", ["Low Emission", "Moderate Emission", "High Emission"]
            )
            probabilities = {
                lbl: class_map[lbl] for lbl in ordered_labels if lbl in class_map
            } or class_map

        thresholds = self.classification_meta.get(
            "thresholds", {"low_max": 1684.0, "moderate_max": 2574.0}
        )
        low_max = float(thresholds.get("low_max", 1684.0))
        mod_max = float(thresholds.get("moderate_max", 2574.0))
        if predicted_value <= low_max:
            reg_implied = "Low Emission"
        elif predicted_value <= mod_max:
            reg_implied = "Moderate Emission"
        else:
            reg_implied = "High Emission"

        agrees = pred_category == reg_implied
        classifier_name = str(
            self.classification_meta.get(
                "selected_classifier",
                type(self.classifier_pipeline.named_steps["model"]).__name__
                if hasattr(self.classifier_pipeline, "named_steps")
                else type(self.classifier_pipeline).__name__,
            )
        )
        agreement_note = (
            "."
            if agrees
            else (
                f"Independent model comparison note: {classifier_name} predicted '{pred_category}', whereas the regression "
                f"estimate ({predicted_value:,.2f} units) falls inside '{reg_implied}' under training percentiles. This occurs "
                "because regression and classification are trained independently."
            )
        )

        return ClassificationPrediction(
            category=pred_category,
            probabilities=probabilities,
            classifier_model=classifier_name,
            thresholds={"low_max": round(low_max, 2), "moderate_max": round(mod_max, 2)},
            regression_implied_category=reg_implied,
            agrees_with_regression=agrees,
            agreement_note=agreement_note,
            threshold_note=str(
                self.classification_meta.get(
                    "limitation_note",
                    "Category boundaries reflect 33rd and 67th percentiles of the 80% training dataset rather than universal certified thresholds.",
                )
            ),
        )

    def _predict_clustering(
        self, input_df: pd.DataFrame, payload: CarbonPredictionRequest
    ) -> ClusteringPrediction | None:
        """Assign user lifestyle to an unsupervised K-Means cluster without using CarbonEmission."""
        if not self.clustering_ready:
            return None
        assert self.kmeans_model is not None and self.kmeans_preprocessor is not None

        X_scaled = self.kmeans_preprocessor.transform(input_df)
        cluster_id = int(self.kmeans_model.predict(X_scaled)[0])

        pca_coords: dict[str, float] | None = None
        if self.pca_transformer is not None:
            coords = self.pca_transformer.transform(X_scaled)[0]
            pca_coords = {"pc1": round(float(coords[0]), 3), "pc2": round(float(coords[1]), 3)}

        profiles = self.clustering_meta.get("cluster_profiles", [])
        cluster_distribution = [
            {
                "cluster_id": int(p["cluster_id"]),
                "cluster_name": str(p["cluster_name"]),
                "population_percentage": float(p["population_percentage"]),
                "mean_emission": float(p["mean_emission"]),
                "color": str(p.get("color", "#16C784")),
            }
            for p in profiles
        ]
        profile = next((p for p in profiles if int(p.get("cluster_id", -1)) == cluster_id), None)
        if profile is None:
            return ClusteringPrediction(
                cluster_id=cluster_id,
                cluster_name=self.clustering_meta.get("cluster_names", {}).get(
                    str(cluster_id), "Balanced Lifestyle Group"
                ),
                description=self.clustering_meta.get("cluster_descriptions", {}).get(
                    str(cluster_id),
                    "Lifestyle cluster derived purely from the 19 behavioral input features.",
                ),
                population_percentage=0.0,
                average_emission=0.0,
                distinguishing_characteristics=[],
                pca_coordinates=pca_coords,
                user_vs_cluster=[],
                cluster_distribution=cluster_distribution,
            )

        bench = profile.get("profile_benchmarks", {})
        user_vs_cluster: list[dict[str, str]] = []
        if bench:
            user_vs_cluster = [
                {
                    "metric": "Primary Transport",
                    "user_value": str(payload.transport),
                    "cluster_value": f"Mode: {bench.get('dominant_transport', '—')}",
                },
                {
                    "metric": "Vehicle Distance (Monthly)",
                    "user_value": f"{payload.vehicle_monthly_distance_km:,.0f} km",
                    "cluster_value": f"Avg: {float(bench.get('avg_distance_km', 0)):,.0f} km",
                },
                {
                    "metric": "Diet Pattern",
                    "user_value": str(payload.diet),
                    "cluster_value": f"Mode: {bench.get('dominant_diet', '—')}",
                },
                {
                    "metric": "Air Travel Frequency",
                    "user_value": str(payload.frequency_of_traveling_by_air),
                    "cluster_value": f"Mode: {bench.get('dominant_air_travel', '—')}",
                },
                {
                    "metric": "Monthly Grocery Bill",
                    "user_value": f"${payload.monthly_grocery_bill:,.0f}",
                    "cluster_value": f"Avg: ${float(bench.get('avg_grocery_bill', 0)):,.0f}",
                },
                {
                    "metric": "New Clothes (Monthly)",
                    "user_value": f"{payload.how_many_new_clothes_monthly:,.0f}",
                    "cluster_value": f"Avg: {float(bench.get('avg_new_clothes', 0)):.1f}",
                },
            ]

        return ClusteringPrediction(
            cluster_id=cluster_id,
            cluster_name=str(profile["cluster_name"]),
            description=str(profile["description"]),
            population_percentage=float(profile["population_percentage"]),
            average_emission=float(profile["mean_emission"]),
            distinguishing_characteristics=list(profile.get("distinguishing_characteristics", [])),
            pca_coordinates=pca_coords,
            user_vs_cluster=user_vs_cluster,
            cluster_distribution=cluster_distribution,
        )

    def predict(self, payload: CarbonPredictionRequest) -> PredictionResponse:
        """Run end-to-end preprocessing + model.predict() on validated lifestyle input."""
        self.ensure_ready()
        assert self.pipeline is not None

        row = payload.to_model_row()
        input_df = pd.DataFrame([row], columns=RAW_INPUT_COLUMNS)

        raw_prediction = float(self.pipeline.predict(input_df)[0])
        # Guard against negative extrapolation on extreme synthetic combinations while preserving raw model output above 0
        predicted_value = round(max(0.0, raw_prediction), 2)

        fallback_name = (
            type(self.pipeline.named_steps["model"]).__name__
            if hasattr(self.pipeline, "named_steps")
            else type(self.pipeline).__name__
        )
        selected_model = self.metadata.get("evaluation", {}).get("selected_model", fallback_name)
        model_version = self.metadata.get("model_version", "2.0.0")

        contrib_method, contrib_note, contributions = self._compute_contributions(input_df, payload)
        dataset_reference = self._build_dataset_reference(predicted_value)
        recommendations = self._build_recommendations(payload)
        classification_pred = self._predict_classification(input_df, predicted_value)
        clustering_pred = self._predict_clustering(input_df, payload)

        return PredictionResponse(
            predicted_carbon_emission=predicted_value,
            selected_model=selected_model,
            model_version=model_version,
            prediction_status="success",
            prediction=RegressionSummary(
                carbon_emission=predicted_value,
                unit="units",
                selected_model=selected_model,
            ),
            classification=classification_pred,
            clustering=clustering_pred,
            submitted_summary=row,
            dataset_reference=dataset_reference,
            contribution_method=contrib_method,
            contribution_note=contrib_note,
            feature_contributions=contributions,
            recommendations=recommendations,
            disclaimer=(
                "Your carbon emission is an approximate machine learning estimate based on the lifestyle "
                "information provided. Predictions come from a pre-collected 10,000-row dataset and may not "
                "represent every geographical region, climate, energy grid, or household context. They should "
                "be used for educational awareness rather than exact scientific measurement."
            ),
        )
