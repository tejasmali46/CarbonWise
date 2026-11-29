"""FastAPI endpoint tests using FastAPI TestClient."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, create_app
from app.services.analytics_service import AnalyticsService
from app.services.model_service import ModelService


def _sample_payload(**overrides) -> dict:
    base = {
        "Body Type": "normal",
        "Sex": "female",
        "Diet": "vegetarian",
        "How Often Shower": "daily",
        "Heating Energy Source": "electricity",
        "Transport": "private",
        "Vehicle Type": "hybrid",
        "Social Activity": "sometimes",
        "Monthly Grocery Bill": 180,
        "Frequency of Traveling by Air": "rarely",
        "Vehicle Monthly Distance Km": 1200,
        "Waste Bag Size": "medium",
        "Waste Bag Weekly Count": 3,
        "How Long TV PC Daily Hour": 4,
        "How Many New Clothes Monthly": 8,
        "How Long Internet Daily Hour": 6,
        "Energy efficiency": "Yes",
        "Recycling": ["Paper", "Plastic", "Glass"],
        "Cooking_With": ["Stove", "Microwave"],
    }
    base.update(overrides)
    return base


def test_health_model_info_analytics_and_visualizations() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["model_loaded"] is True
        assert hdata["classifier_loaded"] is True
        assert hdata["clustering_loaded"] is True

        info = client.get("/api/model-info")
        assert info.status_code == 200
        idata = info.json()
        assert idata["input_feature_count"] == 19
        assert idata["models_evaluated"] == 6
        assert idata["classifiers_evaluated"] == 5
        assert idata["clustering_selected_k"] >= 2
        assert idata["dataset_shape"]["rows"] == 10000

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        adata = analytics.json()
        assert len(adata["evaluation"]["model_comparison"]) == 6
        assert "selected_model" in adata["evaluation"]
        assert "classification" in adata
        assert "clustering" in adata

        cls_info = client.get("/api/classification-info")
        assert cls_info.status_code == 200
        cls_data = cls_info.json()
        assert len(cls_data["classifier_comparison"]) == 5
        assert cls_data["selected_classifier"]

        clu_info = client.get("/api/clustering-info")
        assert clu_info.status_code == 200
        clu_data = clu_info.json()
        assert clu_data["selected_k"] == len(clu_data["cluster_profiles"])
        assert len(clu_data["k_evaluation"]) == 7

        viz = client.get("/api/visualizations")
        assert viz.status_code == 200
        vlist = viz.json()["visualizations"]
        assert len(vlist) >= 18
        img_resp = client.get(vlist[0]["url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"


def test_predict_private_and_non_private_transport() -> None:
    with TestClient(app) as client:
        resp = client.post("/api/predict", json=_sample_payload())
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction_status"] == "success"
        assert data["predicted_carbon_emission"] > 0
        assert data["prediction"]["carbon_emission"] == data["predicted_carbon_emission"]
        assert data["prediction"]["unit"] == "units"
        assert data["classification"] is not None
        assert data["classification"]["category"] in {
            "Low Emission",
            "Moderate Emission",
            "High Emission",
        }
        probs = data["classification"]["probabilities"]
        if probs is not None:
            assert abs(sum(probs.values()) - 1.0) < 1e-2
        assert data["clustering"] is not None
        assert data["clustering"]["cluster_name"]
        assert not data["clustering"]["cluster_name"].startswith("Cluster ")
        assert data["clustering"]["average_emission"] > 0
        assert len(data["clustering"]["user_vs_cluster"]) >= 4
        assert len(data["clustering"]["cluster_distribution"]) >= 2
        assert len(data["feature_contributions"]) == 19
        assert data["dataset_reference"]["dataset_mean"] > 0

        # Non-private transport with empty/omitted vehicle type should normalize cleanly
        resp_walk = client.post(
            "/api/predict",
            json=_sample_payload(
                **{
                    "Transport": "walk/bicycle",
                    "Vehicle Type": None,
                    "Vehicle Monthly Distance Km": 45,
                }
            ),
        )
        assert resp_walk.status_code == 200
        walk_data = resp_walk.json()
        assert walk_data["submitted_summary"]["Vehicle Type"] == "Not Applicable"
        assert walk_data["predicted_carbon_emission"] < data["predicted_carbon_emission"]


def test_predict_validation_errors() -> None:
    with TestClient(app) as client:
        # Negative numeric value
        bad_neg = client.post(
            "/api/predict", json=_sample_payload(**{"Vehicle Monthly Distance Km": -50})
        )
        assert bad_neg.status_code == 422

        # Missing required field
        incomplete = _sample_payload()
        del incomplete["Diet"]
        bad_missing = client.post("/api/predict", json=incomplete)
        assert bad_missing.status_code == 422

        # Invalid category
        bad_cat = client.post("/api/predict", json=_sample_payload(**{"Diet": "keto"}))
        assert bad_cat.status_code == 422

        # Private transport without vehicle type
        bad_private = client.post(
            "/api/predict", json=_sample_payload(**{"Transport": "private", "Vehicle Type": None})
        )
        assert bad_private.status_code == 422


def test_model_unavailable_returns_503(tmp_path: Path) -> None:
    missing_model_service = ModelService(model_path=tmp_path / "does_not_exist.joblib")
    analytics_service = AnalyticsService()
    broken_app = create_app(model_service=missing_model_service, analytics_service=analytics_service)
    with TestClient(broken_app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        resp = client.post("/api/predict", json=_sample_payload())
        assert resp.status_code == 503
