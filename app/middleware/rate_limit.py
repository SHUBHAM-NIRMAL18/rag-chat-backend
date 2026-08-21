"""Redis-based sliding-window rate limiter middleware for FastAPI."""
import time
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from app.core.config import settings
from app.core.logging import get_logger
from app.db.redis import get_redis_client

logger = get_logger(__name__)

# Paths that are exempt from rate limiting
_EXEMPT_PREFIXES = ("/health", "/docs", "/redoc", "/openapi.json", "/ui")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter backed by Redis.

    Limits are applied per client IP (or X-Forwarded-For when behind a proxy).
    Configuration via settings.RATE_LIMIT_REQUESTS and settings.RATE_LIMIT_WINDOW_SECONDS.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path

        # Skip rate limiting for health checks, docs, and static frontend
        if any(path.startswith(prefix) for prefix in _EXEMPT_PREFIXES):
            return await call_next(request)

        # Only rate-limit mutating or expensive endpoints
        if request.method in ("GET",) and "/chat" not in path:
            return await call_next(request)

        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or request.client.host
            if request.client
            else "unknown"
        )
        rate_key = f"ratelimit:{client_ip}"

        try:
            redis = await get_redis_client()
            now = time.time()
            window = settings.RATE_LIMIT_WINDOW_SECONDS
            max_requests = settings.RATE_LIMIT_REQUESTS

            pipe = await redis.pipeline(transaction=True)
            # Remove entries outside the current window
            pipe.zremrangebyscore(rate_key, 0, now - window)
            # Add the current request timestamp
            pipe.zadd(rate_key, {str(now): now})
            # Count requests in the window
            pipe.zcard(rate_key)
            # Set TTL so keys auto-expire
            pipe.expire(rate_key, window)
            results = await pipe.execute()

            request_count = results[2]

            if request_count > max_requests:
                retry_after = int(window - (now - (await redis.zrange(rate_key, 0, 0))[0]))
                logger.warning(f"Rate limit exceeded for {client_ip}: {request_count}/{max_requests}")
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Too many requests. Please slow down.",
                        "retry_after_seconds": max(retry_after, 1),
                    },
                    headers={"Retry-After": str(max(retry_after, 1))},
                )

            response = await call_next(request)
            response.headers["X-RateLimit-Limit"] = str(max_requests)
            response.headers["X-RateLimit-Remaining"] = str(max(0, max_requests - request_count))
            response.headers["X-RateLimit-Reset"] = str(int(now + window))
            return response

        except Exception as e:
            # If Redis is down, don't block requests — just log and pass through
            logger.warning(f"Rate limiter unavailable, passing through: {e}")
            return await call_next(request)
