"""Playwright-powered LangGraph assistant package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = [
	"PlaywrightWebAssistant",
	"launch_app",
	"enable_langsmith",
	"load_langsmith_config",
	"flag_from_env",
	"LangSmithConfig",
]
__version__ = "0.1.0"

if TYPE_CHECKING:  # pragma: no cover - type checking only
	from .app import PlaywrightWebAssistant, launch_app
	from .observability import LangSmithConfig, enable_langsmith, flag_from_env, load_langsmith_config


def __getattr__(name: str) -> Any:
	if name in {"PlaywrightWebAssistant", "launch_app"}:
		module = importlib.import_module(".app", __name__)
		return getattr(module, name)
	if name in {"LangSmithConfig", "enable_langsmith", "flag_from_env", "load_langsmith_config"}:
		module = importlib.import_module(".observability", __name__)
		return getattr(module, name)
	raise AttributeError(f"module '{__name__}' has no attribute '{name}'")