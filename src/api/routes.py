"""
API route definitions.
"""

import logging

from fastapi import APIRouter, HTTPException

from src.adapter_registry import list_adapters
from src.api.schemas import (
    AdapterListResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)
from src.inference import generate_response
from src.model_manager import model_manager

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health():
    """Return the readiness status of the model and available adapters."""
    return HealthResponse(
        status="ok" if model_manager._base_loaded else "loading",
        model_loaded=model_manager._base_loaded,
        active_adapter=model_manager.active_adapter,
        available_adapters=list(list_adapters().keys()),
    )


@router.get(
    "/adapters",
    response_model=AdapterListResponse,
    summary="List available adapters",
    tags=["System"],
)
async def get_adapters():
    """Return metadata about all registered LoRA adapters."""
    return AdapterListResponse(adapters=list_adapters())


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate a response",
    tags=["Inference"],
)
async def generate(request: GenerateRequest):
    """
    Generate a response for the given prompt using the LoRA adapter
    corresponding to the specified ``user_type``.
    """
    try:
        kwargs = {}
        if request.max_new_tokens is not None:
            kwargs["max_new_tokens"] = request.max_new_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature

        result = generate_response(
            prompt=request.prompt,
            user_type=request.user_type.value,
            **kwargs,
        )
        return GenerateResponse(**result)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during generation")
        raise HTTPException(status_code=500, detail="Internal server error") from exc
