"""Games: Drive, level 1. The game, the brains and the scoring are in ../drive.py (shared by every level);
this file runs level 1 and writes results.json and models/ in this folder.

    python3 labs/games-drive/ep01_hold_the_lane/run.py            # evolve + score   (CPU, 3 processes)
    python3 labs/games-drive/ep01_hold_the_lane/run.py score      # score the saved brains again
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import drive  # noqa: E402

if __name__ == "__main__":
    drive.main(1, HERE, sys.argv[1:])
