"""
FastAPI application factory.

Run with:
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router
from src.model_manager import model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the base model + adapters on startup; clean up on shutdown."""
    logger.info("Starting up — loading base model and adapters …")
    model_manager.load_base_model()
    logger.info("Model and adapters ready.")
    yield
    logger.info("Shutting down …")


app = FastAPI(
    title="Dynamic LLM Tuning Adapter API",
    description=(
        "Serve a single Llama 3.1 8B Instruct base model with dynamically "
        "swappable LoRA adapters. Pass `user_type` (customer / partner) to "
        "get responses in the corresponding tone."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
