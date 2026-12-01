"""Keep station-wide pytest discovery usable without the optional Sidecar runtime."""

from importlib.metadata import version
from importlib.util import find_spec


# An explicitly requested ai_assistant/tests directory still checks its own dependencies.
if (any(find_spec(name) is None for name in ("fastapi", "httpx", "openai", "pydantic"))
        or int(version("pydantic").split(".")[0]) < 2):
    collect_ignore = ["tests"]
