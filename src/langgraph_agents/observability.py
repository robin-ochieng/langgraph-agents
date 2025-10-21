"""LangSmith observability helpers."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "LangSmithConfig",
    "flag_from_env",
    "load_langsmith_config",
    "enable_langsmith",
]

LOGGER = logging.getLogger(__name__)


def flag_from_env(value: Optional[str], default: bool = False) -> bool:
    """Return a boolean from *value* respecting common truthy strings."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class LangSmithConfig:
    """Configuration values required to enable LangSmith tracing."""

    enabled: bool
    api_key: Optional[str]
    project: Optional[str]
    endpoint: Optional[str]
    run_name: Optional[str]
    active: bool = False

    @property
    def ready(self) -> bool:
        """Return True when tracing is enabled and an API key is available."""
        return self.enabled and bool(self.api_key)


def load_langsmith_config() -> LangSmithConfig:
    """Load LangSmith configuration values from the environment."""
    return LangSmithConfig(
        enabled=flag_from_env(os.getenv("LANGSMITH_TRACING"), default=False),
        api_key=os.getenv("LANGSMITH_API_KEY"),
        project=os.getenv("LANGSMITH_PROJECT"),
        endpoint=os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        run_name=os.getenv("LANGSMITH_RUN_NAME"),
    )


def enable_langsmith(*, logger: Optional[logging.Logger] = None) -> LangSmithConfig:
    """Enable LangSmith tracing using environment configuration."""
    logger = logger or LOGGER
    config = load_langsmith_config()

    if not config.enabled:
        logger.debug("LangSmith tracing disabled via LANGSMITH_TRACING flag")
        return config

    if not config.api_key:
        logger.warning("LangSmith tracing requested but LANGSMITH_API_KEY is not set")
        return config

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = config.api_key

    if config.project:
        os.environ["LANGCHAIN_PROJECT"] = config.project
    if config.endpoint:
        os.environ["LANGCHAIN_ENDPOINT"] = config.endpoint
    if config.run_name:
        os.environ["LANGCHAIN_SESSION"] = config.run_name

    config.active = True
    logger.info("LangSmith tracing enabled for project '%s'", config.project or "default")
    return config
