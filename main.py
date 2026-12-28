"""Entry point: ``python main.py <command>``. Run ``python main.py --help`` for the commands."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aremdunet.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
