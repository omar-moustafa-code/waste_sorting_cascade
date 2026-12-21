"""Build de-duplicated copies of each dataset after the manual review.

In every confirmed duplicate group exactly ONE image is kept. Copies in the
training-side splits (``train``, ``training``, ``labeled_output``) are kept
first, so duplicates are removed from the evaluation side (``test``,
``external_val``) and cannot leak into it.

For each dataset this writes ``<output-dir>/<name>/`` (original folder layout),
``<name>.zip`` and ``<name>_manifest.csv`` (one row per image, ``kept`` flag).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

import pandas as pd

from greeno.cli import setup_logging
from greeno.config import DATA_DIR, RESULTS_DIR
from greeno.duplicates import GROUPS_FILE, IMAGES_FILE

logger = logging.getLogger("greeno.clean")

DATASETS = ("kaggle_waste", "recyclable_labeled", "true_labels")
KEEP_PRIORITY = ["train", "training", "labeled_output"]


def rank(split: str) -> int:
    s = str(split).lower()
    return KEEP_PRIORITY.index(s) if s in KEEP_PRIORITY else len(KEEP_PRIORITY)


def images_to_drop(images: pd.DataFrame, groups: pd.DataFrame) -> tuple[set[str], int]:
    """Paths to remove (all but the highest-priority member of each group)."""
    info = images.set_index("path")
    drop, label_conflicts = set(), 0
    for _, sub in groups.groupby("group"):
        members = sorted(sub.path.tolist(), key=lambda p: (rank(info.loc[p, "split"]), p))
        drop.update(members[1:])
        if info.loc[members, "class"].nunique() > 1:
            label_conflicts += 1
    return drop, label_conflicts


def build(name: str, analysis_dir: Path, clean_root: Path) -> dict | None:
    images_csv, groups_csv = analysis_dir / IMAGES_FILE, analysis_dir / GROUPS_FILE
    if not images_csv.exists() or not groups_csv.exists():
        logger.warning("[%s] skipped: finish the review and re-run detect_near_duplicates.py "
                       "so that %s exists.", name, groups_csv)
        return None

    images = pd.read_csv(images_csv)
    drop, conflicts = images_to_drop(images, pd.read_csv(groups_csv))

    root = os.path.commonpath([str(Path(p).parent) for p in images.path])
    out = clean_root / name
    if out.exists():
        shutil.rmtree(out)
    kept = 0
    for p in images.path:
        if p in drop:
            continue
        dest = out / Path(p).relative_to(root)  # keeps the original folder structure
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        kept += 1

    images.assign(kept=~images.path.isin(drop)).to_csv(clean_root / f"{name}_manifest.csv",
                                                      index=False)
    shutil.make_archive(str(clean_root / name), "zip", out)
    logger.info("[%s] original %d | removed %d | kept %d | groups with conflicting labels: %d",
                name, len(images), len(drop), kept, conflicts)
    return {"dataset": name, "original": len(images), "removed": len(drop), "kept": kept,
            "label_conflict_groups": conflicts}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-root", type=Path, default=RESULTS_DIR / "duplicates",
                        help="Output folder of detect_near_duplicates.py.")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "clean_datasets")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for name in args.datasets
            if (r := build(name, args.analysis_root / name, args.output_dir))]
    if rows:
        summary = pd.DataFrame(rows)
        logger.info("Summary:\n%s", summary.to_string(index=False))
        summary.to_csv(args.output_dir / "cleaning_summary.csv", index=False)


if __name__ == "__main__":
    main()
