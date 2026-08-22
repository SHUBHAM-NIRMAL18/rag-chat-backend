import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict, Any
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.v1.router import api_router
from app.db.postgres import init_db, close_db, engine
from app.db.redis import get_redis_client, close_redis
from app.api.deps import vector_store_instance
from app.middleware.rate_limit import RateLimitMiddleware
import app.models.document
import app.models.booking

setup_logging(debug=settings.DEBUG)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info(f"Starting {settings.PROJECT_NAME}...")
    try:
        await init_db()
    except Exception as e:
        logger.warning(f"Database initialization warning: {e}")
    # Initialize Qdrant collection once at startup instead of per-request
    try:
        await vector_store_instance.ensure_collection()
    except Exception as e:
        logger.warning(f"Qdrant collection initialization warning: {e}")
    yield
    logger.info(f"Shutting down {settings.PROJECT_NAME}...")
    try:
        await close_db()
    except Exception as e:
        logger.warning(f"Database close warning: {e}")
    try:
        await close_redis()
    except Exception as e:
        logger.warning(f"Redis close warning: {e}")
    try:
        if hasattr(vector_store_instance, "close"):
            await vector_store_instance.close()
    except Exception as e:
        logger.warning(f"Vector store close warning: {e}")


def create_application() -> FastAPI:
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors = []
        for err in exc.errors():
            loc = " -> ".join(str(l) for l in err.get("loc", []))
            msg = err.get("msg", "Invalid value")
            errors.append({"field": loc, "message": msg, "type": err.get("type", "value_error")})
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Request validation failed",
                "errors": errors,
            },
        )

    # Rate limiting middleware (must be added before CORS)
    application.add_middleware(RateLimitMiddleware)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router, prefix=settings.API_V1_STR)

    @application.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/ui/")

    @application.get("/health", tags=["System"], summary="Liveness Probe")
    async def root_health():
        return {"status": "healthy", "project": settings.PROJECT_NAME}

    @application.get("/health/ready", tags=["System"], summary="Readiness Probe with Dependency Health")
    async def readiness_probe():
        components: Dict[str, Any] = {
            "postgres": {"status": "unknown"},
            "redis": {"status": "unknown"},
            "qdrant": {"status": "unknown"},
        }
        all_ok = True

        # Check Postgres
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            components["postgres"] = {"status": "ok"}
        except Exception as e:
            all_ok = False
            components["postgres"] = {"status": "error", "message": str(e)}

        # Check Redis
        try:
            redis_client = await get_redis_client()
            await redis_client.ping()
            components["redis"] = {"status": "ok"}
        except Exception as e:
            all_ok = False
            components["redis"] = {"status": "error", "message": str(e)}

        # Check Qdrant
        try:
            await vector_store_instance.client.get_collections()
            components["qdrant"] = {"status": "ok"}
        except Exception as e:
            all_ok = False
            components["qdrant"] = {"status": "error", "message": str(e)}

        status_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ready" if all_ok else "degraded",
                "project": settings.PROJECT_NAME,
                "components": components,
            },
        )

    frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
    if os.path.exists(frontend_dir):
        application.mount("/ui", StaticFiles(directory=frontend_dir, html=True), name="ui")

    return application


app = create_application()
