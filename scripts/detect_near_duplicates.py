"""Near-duplicate / data-leakage analysis.

Criteria: 64-bit pHash (Hamming <= 10) OR ResNet50 cosine similarity >= 0.90.

Two-pass workflow, per dataset:

  Run 1  finds candidate pairs, writes ``candidate_pairs.csv`` and JPEG review
         sheets. Fill the ``decision`` column by hand (``d`` = duplicate,
         ``n`` = not a duplicate).
  Run 2  (same command) summarises the reviewed pairs and writes
         ``duplicate_groups.csv``. An existing review is never overwritten.

Datasets::

  kaggle-waste        Kaggle "Custom Waste Classification" (stage 4 training data)
  recyclable-labeled  recyclability dataset                 (stage 3 training data)
  true-labels         external validation set + labelled output, restricted to
                      the images listed in the ground-truth Excel file
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from greeno.cli import setup_logging
from greeno.config import DATA_DIR, KAGGLE_WASTE_DIR, RECYCLABLE_DIR, RESULTS_DIR
from greeno.duplicates import PAIRS_FILE, find_candidates, load_rgb, summarize_review
from greeno.io_utils import iter_images, resolve_dataset, split_and_class

logger = logging.getLogger("greeno.duplicates")

KAGGLE_HANDLE = "wasifmahmood01/custom-waste-classification-dataset"
OUT_SUBDIRS = {
    "kaggle-waste": "kaggle_waste",
    "recyclable-labeled": "recyclable_labeled",
    "true-labels": "true_labels",
}


# --------------------------------------------------------------------------- #
# Image tables (path, split, class) for each dataset
# --------------------------------------------------------------------------- #
def folder_table(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Readable images under ``root`` with split/class from the folder layout."""
    paths, bad = [], []
    for p in iter_images(root):
        try:
            load_rgb(p)
            paths.append(p)
        except Exception as exc:  # noqa: BLE001 - record any unreadable file
            bad.append({"path": str(p), "error": str(exc)})
    if not paths:
        raise SystemExit(f"No readable images found under {root}")
    info = pd.DataFrame([split_and_class(p, root) for p in paths], columns=["split", "class"])
    info.insert(0, "path", [str(p) for p in paths])
    return info, pd.DataFrame(bad, columns=["path", "error"])


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(s).lower())


def true_labels_table(sources: dict[str, Path], labels_xlsx: Path, out_dir: Path,
                      filename_col: str | None, label_col: str | None) -> pd.DataFrame:
    """Only images named in the Excel file; ``split`` is the source archive."""
    records = []
    for source, src_path in sources.items():
        root = resolve_dataset(src_path, out_dir / "extracted" / source)
        logger.info("%s: %s -> %s", source, src_path, root)
        records += [(source, p) for p in iter_images(root)]

    sheets = pd.read_excel(labels_xlsx, sheet_name=None)
    df = pd.concat([s.assign(_sheet=n) for n, s in sheets.items()], ignore_index=True)

    by_name, by_stem = {}, {}
    for src, p in records:
        by_name.setdefault(p.name.lower(), []).append((src, p))
        by_stem.setdefault(p.stem.lower(), []).append((src, p))

    def match(value):
        name = Path(str(value).strip().replace("\\", "/")).name.lower()
        return by_name.get(name) or by_stem.get(Path(name).stem) or []

    col = filename_col
    if col is None:  # the column where most values match an image name
        scores = {c: sum(bool(match(v)) for v in df[c].dropna().astype(str).head(500))
                  for c in df.columns if c != "_sheet"}
        col = max(scores, key=scores.get)
        if scores[col] == 0:
            raise SystemExit(f"No Excel column matches the image names. Columns: "
                             f"{list(df.columns)}. Pass --filename-col.")
    lab = label_col
    if lab is None:
        others = [c for c in df.columns if c not in (col, "_sheet")]
        pref = [c for c in others if re.search(r"label|class|categ|true|target", str(c), re.I)]
        small = [c for c in others if df[c].nunique(dropna=True) <= max(2, 0.2 * len(df))]
        lab = (pref or small or [None])[0]
    logger.info("Filename column: %s | label column: %s", col, lab or "(folder name)")

    keep, unmatched = {}, []
    for _, row in df.iterrows():
        value = row[col]
        if pd.isna(value):
            continue
        hits = match(value)
        if not hits:
            unmatched.append(str(value))
            continue
        for src, p in hits:  # a name found in both sources keeps both copies
            keep.setdefault(str(p), (src, p, row[lab] if lab else None))
    logger.info("Excel rows: %d | images kept: %d | unmatched names: %d",
                len(df), len(keep), len(unmatched))
    pd.DataFrame({"name": unmatched}).to_csv(out_dir / "excel_names_not_found.csv", index=False)
    if not keep:
        raise SystemExit("No images from the Excel file were found in the sources.")

    return pd.DataFrame({
        "path": [str(p) for _, p, _ in keep.values()],
        "split": [s for s, _, _ in keep.values()],
        "class": [str(lbl) if lbl is not None and not pd.isna(lbl) else p.parent.name
                  for _, p, lbl in keep.values()],
    })


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR / "duplicates",
                        help="Each dataset gets its own sub-folder here.")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="dataset", required=True)

    kaggle = sub.add_parser("kaggle-waste", help="Kaggle Custom Waste Classification dataset.")
    kaggle.add_argument("--data", type=Path, default=KAGGLE_WASTE_DIR,
                        help="Local copy (directory or .zip). Downloaded with kagglehub if "
                             "it does not exist.")

    rec = sub.add_parser("recyclable-labeled", help="Recyclability dataset.")
    rec.add_argument("--data", type=Path, default=RECYCLABLE_DIR)

    tl = sub.add_parser("true-labels", help="External validation images listed in the Excel.")
    tl.add_argument("--external-val", type=Path, default=DATA_DIR / "raw" / "external_val.zip")
    tl.add_argument("--labeled-output", type=Path,
                    default=DATA_DIR / "raw" / "labeled_output.zip")
    tl.add_argument("--labels-xlsx", type=Path, default=DATA_DIR / "raw" / "true_labels.xlsx")
    tl.add_argument("--filename-col", default=None, help="Excel column with image names.")
    tl.add_argument("--label-col", default=None, help="Excel column with labels.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.verbose)
    out_dir = args.results_root / OUT_SUBDIRS[args.dataset]
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_csv = out_dir / PAIRS_FILE
    if pairs_csv.exists():  # second pass: never overwrite the manual review
        summarize_review(pd.read_csv(pairs_csv), out_dir)
        return

    if args.dataset == "kaggle-waste":
        if not args.data.exists():
            import kagglehub

            root = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
        else:
            root = resolve_dataset(args.data, DATA_DIR / "extracted" / "kaggle_waste")
        info, bad = folder_table(root)
        bad.to_csv(out_dir / "unreadable.csv", index=False)
    elif args.dataset == "recyclable-labeled":
        root = resolve_dataset(args.data, DATA_DIR / "extracted" / "recyclable_labeled_raw")
        info, bad = folder_table(root)
        bad.to_csv(out_dir / "unreadable.csv", index=False)
    else:
        sources = {"external_val": args.external_val, "labeled_output": args.labeled_output}
        info = true_labels_table(sources, args.labels_xlsx, out_dir,
                                 args.filename_col, args.label_col)

    logger.info("Dataset root(s) indexed: %d images", len(info))
    find_candidates(info, out_dir)
    logger.info("Review %s (decision column: d/n), then re-run this command.", pairs_csv)


if __name__ == "__main__":
    main()
