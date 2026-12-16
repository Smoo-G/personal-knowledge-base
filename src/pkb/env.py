from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

_loaded = False


def load_project_env(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load project-local .env without overriding already-set process env vars."""
    global _loaded
    if _loaded:
        return
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    _loaded = True
