"""Run the Phase 1 data build followed by Train-only EDA."""

from src.phase1_data import build_data
from src.phase1_eda import run_eda

if __name__ == "__main__":
    build_data()
    print(run_eda())
