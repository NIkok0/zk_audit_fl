#!/usr/bin/env python3
"""Project-level launcher for ZK-Audit FL experiments."""
from src._bootstrap_pyc import bootstrap

bootstrap()

from src.main import main  # noqa: E402

if __name__ == "__main__":
    main()
