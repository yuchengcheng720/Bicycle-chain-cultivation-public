"""Repository-level pytest hooks.

Markers declared in pytest.ini: `posix_only` items describe POSIX-only
behaviour and are skipped on Windows; `slow` marks heavy checks, which run by
default and can be deselected with -m 'not slow' (magna_accel/tests has its
own conftest that skips its slow items unless --run-slow is given); `gpu`
marks items that need the GPU environment.
"""

import sys

import pytest


def pytest_collection_modifyitems(config, items):
    if sys.platform.startswith("win"):
        skip = pytest.mark.skip(reason="POSIX-only behaviour, skipped on Windows")
        for item in items:
            if "posix_only" in item.keywords:
                item.add_marker(skip)
