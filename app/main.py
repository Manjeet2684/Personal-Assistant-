import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import chat, documents, health, search, spaces
from app.config import Settings, get_settings
from app.logging import configure_logging, new_request_id, set_request_id
from app.state import AppState

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    if getattr(app.state, "pa", None) is None:
        app.state.pa = AppState(settings)
    logger.info(
        "Personal Assistant ready on http://%s:%d (embeddings=%s, llm=%s)",
        settings.pa_host,
        settings.pa_port,
        app.state.pa.embedder.model_name,
        getattr(app.state.pa.llm, "name", "unknown"),
    )
    try:
        yield
    finally:
        app.state.pa.close()


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()

    app = FastAPI(
        title="Personal Assistant",
        version="1.0.0",
        description="Local-first knowledge assistant over your own documents.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.pa = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://{settings.pa_host}:{settings.pa_port}",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = new_request_id()
        set_request_id(request_id)
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        from app.logging import get_request_id

        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.detail, "request_id": get_request_id()},
            headers={"X-Request-Id": get_request_id()},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        from app.logging import get_request_id

        return JSONResponse(
            status_code=422,
            content={
                "error": "Invalid request.",
                "details": exc.errors()[:5],
                "request_id": get_request_id(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        from app.logging import get_request_id

        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error.", "request_id": get_request_id()},
        )

    app.include_router(health.router)
    app.include_router(spaces.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(chat.router)

    if STATIC_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(STATIC_DIR / "index.html")

    else:  # pragma: no cover - dev convenience before the UI is built

        @app.get("/", include_in_schema=False)
        def index_placeholder():
            return JSONResponse(
                {
                    "name": "Personal Assistant",
                    "ui": "not built - run 'npm install && npm run build' in web/",
                    "docs": "/docs",
                }
            )

    return app


app = create_app()
