"""
Pydantic request / response schemas for the API.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class UserType(str, Enum):
    """Supported user types that map to LoRA adapters."""

    customer = "customer"
    partner = "partner"


class GenerateRequest(BaseModel):
    """Request body for the /generate endpoint."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="The user's question or instruction.",
        json_schema_extra={
            "examples": ["What is the status of my order #12345?"]
        },
    )
    user_type: UserType = Field(
        ...,
        description="Type of user — determines which LoRA adapter to use.",
    )
    max_new_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=1024,
        description="Maximum number of tokens to generate (overrides server default).",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (overrides server default).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "What is the status of my order #12345?",
                    "user_type": "customer",
                },
                {
                    "prompt": "What is the status of my order #12345?",
                    "user_type": "partner",
                },
            ]
        }
    }


class GenerateResponse(BaseModel):
    """Response body for the /generate endpoint."""

    user_type: str = Field(description="The user type that was requested.")
    adapter_used: str = Field(description="Name of the LoRA adapter that was activated.")
    prompt: str = Field(description="The original user prompt.")
    response: str = Field(description="Generated response from the model.")


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str
    model_loaded: bool
    active_adapter: Optional[str] = None
    available_adapters: list[str] = []


class AdapterListResponse(BaseModel):
    """Response body for the /adapters endpoint."""

    adapters: dict
