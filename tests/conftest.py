"""Shared by all tests: the scripts folder is importable, no plot windows, one thread per process."""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from sunsail_uq.config import PROJECT_ROOT  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
