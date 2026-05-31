import logging
import logging.config
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import video, stream, shot, logs
from app.services.inference import load_model, MODEL_PATH

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,  # override uvicorn's logging config which would otherwise suppress this
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio
    logs.set_event_loop(asyncio.get_running_loop())
    logs.attach_log_handler()
    logger.info("=== Hooper Vision API starting (v%s) ===", app.version)
    logger.info("CORS origins: %s", settings.cors_origins)
    logger.debug("Registered routers: /video, /stream, /shot, /logs")
    load_model()
    logger.info("YOLOv8 model ready — weights: %s", MODEL_PATH)
    yield
    logger.info("=== Hooper Vision API shutting down ===")


app = FastAPI(
    title="Hooper Vision",
    description="Basketball analysis API powered by YOLOv8",
    version="0.1.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS
# Allow requests from the Vite dev server (and any origins listed in settings)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(video.router,  prefix="/video",  tags=["video"])
app.include_router(stream.router, prefix="/stream", tags=["stream"])
app.include_router(shot.router,   prefix="/shot",   tags=["shot"])
app.include_router(logs.router,   prefix="/logs",   tags=["logs"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", tags=["health"])
async def health_check():
    """Returns service liveness status."""
    return {"status": "ok", "service": "Hooper Vision"}
