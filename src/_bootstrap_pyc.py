"""Load src modules from cached bytecode when .py sources are missing."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _PROJECT_ROOT / "src"
_LOADED: set[str] = set()

# Import order matters because of cross-module dependencies.
_MODULE_ORDER = [
    "src.fl.models",
    "src.utils.optimizers",
    "src.utils.fed_utils",
    "src.audit.hash_utils",
    "src.audit.merkle",
    "src.audit.bloom",
    "src.audit.commitment",
    "src.audit.receipt",
    "src.audit.proof_record",
    "src.blockchain.ledger_client",
    "src.blockchain.real_ledger_client",
    "src.utils.metrics_collector",
    "src.fl.client",
    "src.fl.server",
    "src.utils.visualization",
    "src.main",
]


def _pyc_path(module_name: str) -> Path:
    parts = module_name.split(".")
    path = _SRC_ROOT
    for part in parts[1:]:
        path = path / part
    return path.parent / "__pycache__" / f"{parts[-1]}.cpython-39.pyc"


def _ensure_packages() -> None:
    packages = {
        "src": _SRC_ROOT,
        "src.fl": _SRC_ROOT / "fl",
        "src.audit": _SRC_ROOT / "audit",
        "src.blockchain": _SRC_ROOT / "blockchain",
        "src.utils": _SRC_ROOT / "utils",
        "src.attacks": _SRC_ROOT / "attacks",
        "src.data": _SRC_ROOT / "data",
    }
    for name, path in packages.items():
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def _load_module(module_name: str) -> None:
    if module_name in _LOADED:
        return

    pyc = _pyc_path(module_name)
    if not pyc.exists():
        raise ImportError(f"Missing bytecode cache: {pyc}")

    spec = importlib.util.spec_from_file_location(module_name, str(pyc))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec for {module_name}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _LOADED.add(module_name)


def bootstrap() -> None:
    """Load all project modules from .pyc caches."""
    _ensure_packages()
    for module_name in _MODULE_ORDER:
        _load_module(module_name)
