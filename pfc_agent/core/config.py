"""Unified relative-path & configuration loader (zero hardcoded machine paths)."""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
CONFIG_PATH = PROJECT_ROOT / "config.json"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config.example.json"


def load_config() -> dict:
    """Load config.json (falling back to config.example.json) with env overrides."""
    src = CONFIG_PATH if CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH
    cfg = json.loads(src.read_text(encoding="utf8"))

    # Environment variable overrides (convenient for Docker / CI / quick sharing)
    if os.environ.get("PFC_API_BASE"):
        cfg["api_base"] = os.environ["PFC_API_BASE"].strip()
    if os.environ.get("PFC_API_KEY"):
        cfg["api_key"] = os.environ["PFC_API_KEY"].strip()
    if os.environ.get("PFC_PORT"):
        cfg.setdefault("server", {})["port"] = int(os.environ["PFC_PORT"])

    # Optional auto-discovery of local DSH gateway key if user left placeholder
    if cfg.get("api_key") in ("", "YOUR_API_KEY_HERE", None):
        dsh_key = Path.home() / ".dsh" / "openai-gateway" / "api-key"
        if dsh_key.exists():
            try:
                cfg["api_key"] = dsh_key.read_text(encoding="utf8").strip()
            except OSError:
                pass
    return cfg


def ensure_runtime_dirs():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR
