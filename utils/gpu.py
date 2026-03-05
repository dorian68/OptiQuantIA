from __future__ import annotations

import logging
from typing import Optional


logger = logging.getLogger(__name__)


def get_cupy() -> Optional[object]:
    try:
        import cupy as cp
    except Exception:
        return None
    return cp


def gpu_available() -> bool:
    cp = get_cupy()
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False
