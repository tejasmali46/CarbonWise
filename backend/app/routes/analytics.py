"""Analytics, model info, health, and visualization endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from app.services.analytics_service import AnalyticsNotAvailableError

router = APIRouter(prefix="/api", tags=["Analytics"])


@router.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    """Return service health and model readiness status."""
    model_service = request.app.state.model_service
    analytics_service = request.app.state.analytics_service
    model_ready = bool(model_service.is_ready)
    analytics_ready = True
    try:
        analytics_service.get_analytics()
    except AnalyticsNotAvailableError:
        analytics_ready = False

    return {
        "status": "ok" if model_ready else "degraded",
        "model_loaded": model_ready,
        "classifier_loaded": bool(model_service.classifier_ready),
        "clustering_loaded": bool(model_service.clustering_ready),
        "analytics_loaded": analytics_ready,
        "model_error": model_service.load_error,
        "model_version": model_service.metadata.get("model_version", "unknown"),
    }


@router.get("/classification-info")
def get_classification_info(request: Request) -> dict[str, Any]:
    """Return emission classifier comparison, selected best classifier, thresholds, and confusion matrix."""
    analytics_service = request.app.state.analytics_service
    try:
        return analytics_service.get_classification_info()
    except AnalyticsNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/clustering-info")
def get_clustering_info(request: Request) -> dict[str, Any]:
    """Return K-Means elbow/silhouette evaluation, PCA scatter points, and dynamic lifestyle profiles."""
    analytics_service = request.app.state.analytics_service
    try:
        return analytics_service.get_clustering_info()
    except AnalyticsNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/model-info")
def get_model_info(request: Request) -> dict[str, Any]:
    """Return selected model details, schema categories, split configuration, and CV stats."""
    analytics_service = request.app.state.analytics_service
    try:
        return analytics_service.get_model_info()
    except AnalyticsNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/analytics")
def get_analytics(request: Request) -> dict[str, Any]:
    """Return full dataset statistics, model comparison results, feature importance, and diagnostics."""
    analytics_service = request.app.state.analytics_service
    try:
        return analytics_service.get_analytics()
    except AnalyticsNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/visualizations")
def list_visualizations(request: Request) -> dict[str, Any]:
    """Return list of generated EDA and evaluation visualization images."""
    analytics_service = request.app.state.analytics_service
    try:
        return {"visualizations": analytics_service.get_visualizations()}
    except AnalyticsNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/visualizations/{filename}")
def get_visualization_image(filename: str, request: Request) -> FileResponse:
    """Serve a generated visualization PNG safely from backend/reports/figures."""
    analytics_service = request.app.state.analytics_service
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".png"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid visualization filename.")
    target_path = analytics_service.figures_dir / safe_name
    if not target_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Visualization not found.")
    return FileResponse(path=target_path, media_type="image/png")
