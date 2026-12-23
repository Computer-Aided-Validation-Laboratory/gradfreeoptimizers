"""The harness is imported as ``harness`` from benchmarks/, as the scripts do."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
