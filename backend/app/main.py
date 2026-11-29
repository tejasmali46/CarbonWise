"""FastAPI application entry point for CarbonWise."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.routes.analytics import router as analytics_router
from app.routes.prediction import router as prediction_router
from app.services.analytics_service import AnalyticsService
from app.services.model_service import ModelService


def _get_allowed_origins() -> list[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    model_service: ModelService | None = None,
    analytics_service: AnalyticsService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        ms = model_service or ModelService()
        ans = analytics_service or AnalyticsService()
        ms.load()
        ans.load()
        app_instance.state.model_service = ms
        app_instance.state.analytics_service = ans
        yield

    application = FastAPI(
        title="CarbonWise API",
        description=(
            "Supervised Machine Learning Regression API for personal carbon footprint prediction "
            "trained on the 10,000-record Carbon Emission dataset."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    application.include_router(analytics_router)
    application.include_router(prediction_router)

    @application.get("/", tags=["Root"])
    def root() -> dict[str, str]:
        return {
            "application": "CarbonWise",
            "tagline": "Understand Your Impact. Predict Your Footprint. Build a Greener Future.",
            "docs": "/docs",
            "health": "/api/health",
        }

    return application


app = create_app()
