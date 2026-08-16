import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.v1.router import api_router
from app.db.postgres import init_db, close_db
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
    yield
    logger.info(f"Shutting down {settings.PROJECT_NAME}...")
    try:
        await close_db()
    except Exception as e:
        logger.warning(f"Database close warning: {e}")


def create_application() -> FastAPI:
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router, prefix=settings.API_V1_STR)

    @application.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/ui/")

    @application.get("/health", tags=["System"])
    async def root_health():
        return {"status": "healthy", "project": settings.PROJECT_NAME}

    frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
    if os.path.exists(frontend_dir):
        application.mount("/ui", StaticFiles(directory=frontend_dir, html=True), name="ui")

    return application


app = create_application()
