"""Small helpers shared by the command-line scripts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from greeno.config import MODELS_DIR, RESULTS_DIR


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 50)


def base_parser(description: str, results_subdir: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR,
                        help="Where trained .keras models are written / read.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / results_subdir,
                        help="Where tables and figures are written.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    return parser


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    logging.getLogger("greeno").info("Saved %s", path)
    return path
