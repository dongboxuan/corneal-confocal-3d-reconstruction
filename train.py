"""Project-root training launcher for Windows-friendly usage.

Run from the repository root with:
    python train.py
"""

from pathlib import Path
import runpy
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train.py"
SRC_DIR = str(TRAIN_SCRIPT.parent)


if __name__ == "__main__":
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
