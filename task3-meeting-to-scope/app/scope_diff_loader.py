"""Dynamic loader for the hyphenated `scope-diff/engine.py` Python module."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

_ENGINE_PATH = Path(__file__).resolve().parents[1] / "scope-diff" / "engine.py"


def load_scope_diff_engine() -> ModuleType:
    """Load and cache `scope-diff/engine.py` as a standard Python module."""
    module_name = "scope_diff_engine"
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, _ENGINE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"Unable to locate scope-diff engine at {_ENGINE_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
