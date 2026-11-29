"""Prediction endpoint routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.prediction_schema import CarbonPredictionRequest, PredictionResponse
from app.services.model_service import ModelUnavailableError

router = APIRouter(prefix="/api", tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict_carbon_footprint(payload: CarbonPredictionRequest, request: Request) -> PredictionResponse:
    """Predict personal CarbonEmission from 19 lifestyle features using the saved ML pipeline."""
    model_service = request.app.state.model_service
    try:
        return model_service.predict(payload)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc
