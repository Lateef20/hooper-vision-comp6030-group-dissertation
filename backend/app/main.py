import logging
import logging.config
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import video, stream, shot
from app.services.inference import load_model, MODEL_PATH

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the YOLOv8 model once on startup; release nothing on shutdown."""
    load_model()
    logger.info("YOLOv8 model ready — weights: %s", MODEL_PATH)
    yield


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
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(video.router,  prefix="/video",  tags=["video"])
app.include_router(stream.router, prefix="/stream", tags=["stream"])
app.include_router(shot.router,   prefix="/shot",   tags=["shot"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", tags=["health"])
async def health_check():
    """Returns service liveness status."""
    return {"status": "ok", "service": "Hooper Vision"}
