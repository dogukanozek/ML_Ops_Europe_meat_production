"""
main.py
-------
FastAPI entry point for the European Meat Production Country Classifier service.
Configures lifespan loading, middleware, route handling, and strict error formatters.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.config import settings
from app.models.schemas import ErrorResponse
from app.utils.model_loader import model_service
from monitoring import record_validation_error, set_model_loaded, setup_metrics
from monitoring.evidently import drift_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager that loads ML models into RAM on startup."""
    print("=" * 60)
    print(f"[STARTUP] Starting {settings.PROJECT_NAME} (v{settings.VERSION})...")
    try:
        model_service.load()
        set_model_loaded(True)
        print("[STARTUP] ML models and encoders loaded successfully into memory.")
    except Exception as exc:
        set_model_loaded(False)
        print(f"[STARTUP ERROR] Model loading failed: {exc}")
    print("=" * 60)

    yield

    set_model_loaded(False)
    print("=" * 60)
    print(f"[SHUTDOWN] Stopping {settings.PROJECT_NAME}...")
    print("=" * 60)


def create_application() -> FastAPI:
    """Builds and configures the FastAPI application instance."""
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=settings.DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include Routes
    app.include_router(api_router)
    app.include_router(drift_router)

    # Monitoring (Prometheus /metrics)
    setup_metrics(app, enabled=settings.ENABLE_METRICS)

    # Root diagnostic endpoint
    @app.get("/", tags=["Root"])
    async def root_overview() -> dict:
        return {
            "service": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "documentation": "/docs",
            "health_check": "/health",
            "prediction_endpoint": "/predict",
            "metrics_endpoint": "/metrics",
            "drift_monitoring": "/monitoring/drift/status",
        }

    # Exception Handler: Pydantic Validation Failures (422 Unprocessable Entity)
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        record_validation_error()
        errors = []
        for err in exc.errors():
            loc = " -> ".join([str(l) for l in err.get("loc", []) if l != "body"])
            msg = err.get("msg", "Invalid value")
            err_type = err.get("type", "value_error")

            # Human-friendly formatting for extra fields
            if "extra_forbidden" in err_type:
                msg = f"Extra field '{loc}' is forbidden. Unrecognized fields are not permitted."

            errors.append(
                {
                    "field": loc if loc else "root",
                    "type": err_type,
                    "message": msg,
                }
            )

        error_response = ErrorResponse(
            status="error",
            error_code="VALIDATION_ERROR",
            message="Input data validation failed. Check field types, non-negative constraints, or extra fields.",
            details=errors,
        )
        return JSONResponse(
            status_code=422,
            content=error_response.model_dump(),
        )

    return app


app = create_application()
