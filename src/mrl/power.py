"""Keep a laptop awake through long GPU jobs."""

import os
from contextlib import contextmanager


@contextmanager
def keep_awake():
    """Hold off idle sleep while the block runs (Windows only). A laptop that went to sleep
    mid-run once failed to resume (project 1). Closing the lid or pressing the power button
    still puts it to sleep: both stalls of 2026-12-27 were that ("Button or Lid")."""
    if os.name != "nt":
        yield
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
