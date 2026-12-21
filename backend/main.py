"""
Data Analyst Agent — FastAPI Backend
Production-ready REST API for AI-powered data analytics.
"""
from __future__ import annotations

import os
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.exceptions import RequestValidationError
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import (
    routes_anomalies,
    routes_cleaning,
    routes_config,
    routes_datasets,
    routes_document,
    routes_explorer,
    routes_forecasting,
    routes_insights,
    routes_query,
    routes_reports,
    routes_visualizations,
)

app = FastAPI(
    title="Data Analyst Agent API",
    description="Production-grade AI-powered data analytics API powered by FastAPI and Groq LLM models.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

class BodyLimit:
    """Count actual bytes too, including chunked multipart requests."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            return await self.app(scope, receive, send)
        request = Request(scope)
        origin = request.headers.get("origin")
        if origin and origin != f"https://{request.headers.get('host')}" and origin not in origins:
            return await JSONResponse({"detail": "Cross-site request denied"}, 403)(scope, receive, send)
        limit = 2 << 20
        if scope["path"].rstrip("/") == "/api/datasets/upload":
            limit = (int(os.getenv("MAX_UPLOAD_SIZE_MB", "100")) + 1) << 20
        if int(request.headers.get("content-length", "0")) > limit:
            return await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)

        async def limited():
            nonlocal limit
            message = await receive()
            limit -= len(message.get("body", b""))
            if limit < 0:
                raise StarletteHTTPException(413, "Request too large")
            return message

        await self.app(scope, limited, send)


app.add_middleware(BodyLimit)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Validation errors can otherwise echo credentials from submitted JSON.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()
    ]})


# CORS configuration
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
env_origins = os.environ.get("ALLOWED_ORIGINS", "")
origins = [o.strip() for o in env_origins.split(",") if o.strip()] if env_origins else (
    [] if os.getenv("REQUIRE_AZURE_AUTH") == "1" else default_origins
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, (StarletteHTTPException, RequestValidationError)):
        raise exc
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/api/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "Data Analyst Agent API",
        "version": "2.0.0",
    }


# Register all API routers under /api
app.include_router(routes_config.router, prefix="/api")
app.include_router(routes_datasets.router, prefix="/api")
app.include_router(routes_cleaning.router, prefix="/api")
app.include_router(routes_explorer.router, prefix="/api")
app.include_router(routes_query.router, prefix="/api")
app.include_router(routes_document.router, prefix="/api")
app.include_router(routes_visualizations.router, prefix="/api")
app.include_router(routes_insights.router, prefix="/api")
app.include_router(routes_forecasting.router, prefix="/api")
app.include_router(routes_anomalies.router, prefix="/api")
app.include_router(routes_reports.router, prefix="/api")

# Serve frontend build if dist folder exists with SPA fallback
frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        if full_path.startswith(("api", "docs", "redoc", "openapi.json")):
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        target_file = (frontend_dist / full_path).resolve()
        if not target_file.is_relative_to(frontend_dist.resolve()):
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        if full_path and target_file.is_file():
            return FileResponse(target_file)
        return FileResponse(frontend_dist / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)
