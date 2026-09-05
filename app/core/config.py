from typing import Optional
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    PROJECT_NAME: str = "RAG Chat Backend"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = False

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-flash-latest"
    EMBEDDING_MODEL: str = "gemini-embedding-001"

    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = Field(5432, ge=1, le=65535)
    POSTGRES_DB: str = "rag_chat_db"
    DATABASE_URL: Optional[str] = None

    @property
    def async_database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = Field(6333, ge=1, le=65535)
    QDRANT_GRPC_PORT: int = Field(6334, ge=1, le=65535)
    QDRANT_COLLECTION_NAME: str = "document_chunks"
    QDRANT_VECTOR_SIZE: int = Field(768, ge=1)

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = Field(6379, ge=1, le=65535)
    REDIS_PASSWORD: Optional[str] = None
    REDIS_URL: Optional[str] = None
    REDIS_SESSION_TTL: int = Field(86400, ge=60)
    REDIS_MEMORY_MAX_MESSAGES: int = Field(100, ge=10, le=1000)

    @property
    def redis_connection_url(self) -> str:
        if self.REDIS_URL:
            return self.REDIS_URL
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/0"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/0"

    CORS_ORIGINS: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS into a list."""
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    RATE_LIMIT_REQUESTS: int = Field(30, ge=1)
    RATE_LIMIT_WINDOW_SECONDS: int = Field(60, ge=1)

    EMBEDDING_CACHE_TTL: int = Field(3600, ge=60)

    DEFAULT_CHUNK_SIZE: int = Field(500, ge=50, le=10000)
    DEFAULT_CHUNK_OVERLAP: int = Field(50, ge=0, le=5000)
    TOP_K_RETRIEVAL: int = Field(4, ge=1, le=50)

    ENABLE_QUERY_REWRITING: bool = True
    ENABLE_RERANKING: bool = True
    RERANKER_MODEL: str = "ms-marco-TinyBERT-L-2-v2"
    RETRIEVAL_SCORE_THRESHOLD: float = Field(0.35, ge=0.0, le=1.0)
    RETRIEVAL_CANDIDATES_LIMIT: int = Field(12, ge=1, le=50)

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.DEFAULT_CHUNK_OVERLAP >= self.DEFAULT_CHUNK_SIZE:
            raise ValueError("DEFAULT_CHUNK_OVERLAP must be strictly less than DEFAULT_CHUNK_SIZE.")
        return self


settings = Settings()
