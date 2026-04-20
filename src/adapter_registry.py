"""
Adapter Registry — maps user types to adapter directories and metadata.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from config.settings import CUSTOMER_ADAPTER_DIR, PARTNER_ADAPTER_DIR


@dataclass(frozen=True)
class AdapterInfo:
    """Metadata for a single LoRA adapter."""

    name: str
    path: Path
    description: str
    system_message: str


# ---------------------------------------------------------------------------
# Registry of available adapters
# ---------------------------------------------------------------------------
ADAPTER_REGISTRY: Dict[str, AdapterInfo] = {
    "customer": AdapterInfo(
        name="customer",
        path=CUSTOMER_ADAPTER_DIR,
        description="Warm, friendly, emoji-rich tone for end customers",
        system_message=(
            "You are a friendly and enthusiastic e-commerce customer support assistant. "
            "Use a warm, casual tone with emojis and be helpful."
        ),
    ),
    "partner": AdapterInfo(
        name="partner",
        path=PARTNER_ADAPTER_DIR,
        description="Formal, professional tone for business partners",
        system_message=(
            "You are a professional e-commerce business partner support assistant. "
            "Use formal language, reference partner portals, SLAs, and business terms."
        ),
    ),
}


def get_adapter_info(user_type: str) -> AdapterInfo:
    """Return adapter info for the given user type, or raise ValueError."""
    user_type = user_type.lower().strip()
    if user_type not in ADAPTER_REGISTRY:
        valid = ", ".join(ADAPTER_REGISTRY.keys())
        raise ValueError(
            f"Unknown user_type '{user_type}'. Valid options: {valid}"
        )
    return ADAPTER_REGISTRY[user_type]


def list_adapters() -> Dict[str, dict]:
    """Return a serialisable summary of all registered adapters."""
    return {
        key: {
            "name": info.name,
            "path": str(info.path),
            "description": info.description,
        }
        for key, info in ADAPTER_REGISTRY.items()
    }
