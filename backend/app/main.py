"""FastAPI application entry point for ArogyaSaathi Healthcare Navigation.

This module exposes the production REST API for the ArogyaSaathi healthcare
navigation educational prototype. It orchestrates the HealthcareNavigationService
to provide:
- High-speed deterministic emergency triage routing.
- Document-grounded public health navigation for Maharashtra.
- Structured abstention for unindexed, unverified, or out-of-scope requests.
- Health monitoring and safe error handling without internal detail or credential leakage.
"""

import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.schemas.requests import HealthcareQueryRequest
from app.schemas.responses import ArogyaResponse
from app.synthesis.providers.gemini import sanitize_error_message
from app.synthesis.service import HealthcareNavigationService

logger = logging.getLogger(__name__)


# ==============================================================================
# Response Models for System Metadata
# ==============================================================================


class HealthStatusResponse(BaseModel):
    """Safe system status metadata model that exposes no credentials or internal paths."""

    status: Literal["healthy", "degraded", "unhealthy"] = "healthy"
    service: str = "ArogyaSaathi Healthcare Navigation API"
    version: str = __version__
    provider: str = Field(
        default="mock",
        description="Active provider mode (e.g. 'mock' or 'gemini').",
    )
    environment: str = Field(
        default="offline",
        description="Operational connectivity posture.",
    )
    total_documents: int = Field(
        default=0,
        ge=0,
        description="Total documents catalogued in the active registry.",
    )
    indexed_documents: int = Field(
        default=0,
        ge=0,
        description="Number of official documents fully indexed in the production search index.",
    )


class RootMetadataResponse(BaseModel):
    """Root endpoint service metadata."""

    message: str = "ArogyaSaathi Healthcare Navigation API"
    version: str = __version__
    docs_url: str = "/docs"
    health_url: str = "/api/v1/health"
    ui_url: str = "/ui"


# ==============================================================================
# Dependency Provider
# ==============================================================================


def get_navigation_service(request: Request) -> HealthcareNavigationService:
    """Dependency provider for HealthcareNavigationService stored on application state."""
    service: HealthcareNavigationService | None = getattr(request.app.state, "service", None)
    if service is None:
        service = HealthcareNavigationService.create_production_service()
        request.app.state.service = service
    return service


# ==============================================================================
# Application Factory
# ==============================================================================


def create_app(
    service: HealthcareNavigationService | None = None,
    *,
    load_production_index: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Args:
        service: Optional pre-configured HealthcareNavigationService instance.
                 If omitted, initializes production-indexed service if load_production_index=True,
                 or an empty baseline service if load_production_index=False.
        load_production_index: Whether to promote and index official IPHS guidelines
                 into the default service (default True).

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="ArogyaSaathi Healthcare Navigation API",
        description=(
            "Multilingual, document-grounded public healthcare navigation educational assistant "
            "for Maharashtra, India. Features deterministic emergency detection and strict "
            "evidence-based abstention."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # 1. State initialization
    if service is not None:
        active_service = service
    elif load_production_index:
        active_service = HealthcareNavigationService.create_production_service()
    else:
        active_service = HealthcareNavigationService()

    app.state.service = active_service

    # 2. CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. Global Exception Handlers
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Handle request schema validation errors with clean, safe diagnostics."""
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": jsonable_encoder(exc.errors()),
                "error_type": "request_validation_error",
                "message": "The request payload failed validation against the required schema.",
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle unexpected exceptions safely without leaking tracebacks, API keys, or paths."""
        raw_msg = str(exc)
        sanitized_msg = sanitize_error_message(raw_msg)
        logger.error(
            "Unhandled server exception during request %s: %s",
            request.url.path,
            sanitized_msg,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An unexpected error occurred while processing the healthcare navigation request.",
                "error_type": "internal_server_error",
            },
        )

    # 4. Endpoints
    @app.get(
        "/",
        response_model=RootMetadataResponse,
        summary="Service root metadata",
        tags=["System"],
    )
    async def root() -> RootMetadataResponse:
        """Return basic metadata about the ArogyaSaathi API."""
        return RootMetadataResponse()

    @app.get(
        "/health",
        response_model=HealthStatusResponse,
        summary="System health check",
        tags=["System"],
    )
    @app.get(
        "/api/v1/health",
        response_model=HealthStatusResponse,
        summary="System health check (v1)",
        tags=["System"],
    )
    async def health_check(
        nav_service: Annotated[HealthcareNavigationService, Depends(get_navigation_service)],
    ) -> HealthStatusResponse:
        """Report application health status, document index counts, and provider mode safely.

        Exposes zero credentials, environment variables, or secret configuration.
        """
        registry = nav_service.document_registry
        total_docs = len(registry.documents)
        indexed_docs = sum(1 for doc in registry.documents if doc.is_indexed)

        provider_name = "mock"
        env_mode = "offline"
        prov_type = type(nav_service.provider).__name__
        if prov_type == "GeminiProvider":
            provider_name = "gemini"
            env_mode = "live"
        else:
            provider_name = "mock"
            env_mode = "offline"

        return HealthStatusResponse(
            status="healthy",
            service="ArogyaSaathi Healthcare Navigation API",
            version=__version__,
            provider=provider_name,
            environment=env_mode,
            total_documents=total_docs,
            indexed_documents=indexed_docs,
        )

    @app.post(
        "/api/v1/chat",
        response_model=ArogyaResponse,
        summary="Submit healthcare navigation query",
        description=(
            "Accepts a user query, evaluates deterministic emergency indicators prior to "
            "retrieval or model invocation, retrieves verified public health documents, and "
            "synthesizes a grounded navigation response or structured abstention."
        ),
        tags=["Navigation"],
    )
    @app.post(
        "/chat",
        response_model=ArogyaResponse,
        include_in_schema=False,
    )
    async def chat_endpoint(
        request: HealthcareQueryRequest,
        nav_service: Annotated[HealthcareNavigationService, Depends(get_navigation_service)],
    ) -> Any:
        """Process a healthcare navigation request and return a structured ArogyaResponse."""
        response = nav_service.navigate(request)
        return response

    # 5. Static Frontend Serving (when frontend/dist exists)
    frontend_dist = (Path(__file__).resolve().parent.parent.parent / "frontend" / "dist").resolve()
    if frontend_dist.is_dir():
        app.mount("/ui", StaticFiles(directory=str(frontend_dist), html=True), name="frontend-ui")
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    return app


# Default ASGI application instance for uvicorn app.main:app
app: FastAPI = create_app()
