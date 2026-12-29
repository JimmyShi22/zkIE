"""Historical import path; shared implementation now lives in research/common.

For byte-exact historical reproduction use the source pin in that stage report.
This compatibility import preserves current callers without duplicating kernels.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.numeric import *  # noqa: F401,F403
