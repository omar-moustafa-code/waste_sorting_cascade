"""Download every dataset used by the waste sorting cascade into ``data/raw/``.

  data/raw/waste_sorting_cascade_datasets/   stages 1-2  Hugging Face (this project)
  data/raw/recyclable_labeled/               stage 3     GitHub chrisfejiro/BinaryClassification-
                                                         Recyclables-and-non-Recyclables-
                                                         (DatasetFinal/, pinned commit)
  data/raw/kaggle_waste/                     stage 4     Kaggle wasifmahmood01/
                                                         custom-waste-classification-dataset

The external-validation images and their ground truth are not public; place
them in ``data/raw/`` yourself (see ``data/README.md``).

Examples::

    python scripts/download_datasets.py                 # everything
    python scripts/download_datasets.py --only hf github
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from greeno.cli import setup_logging
from greeno.config import HF_DATASETS_DIR, KAGGLE_WASTE_DIR, RAW_DIR, RECYCLABLE_DIR

logger = logging.getLogger("greeno.download")

HF_REPO = "omarmoustafa/waste_sorting_cascade_datasets"
GITHUB_REPO = "https://github.com/chrisfejiro/BinaryClassification-Recyclables-and-non-Recyclables-"
GITHUB_COMMIT = "3b00922503e125d91871e10d3e5304c9db487575"
GITHUB_SUBDIR = "DatasetFinal"
KAGGLE_HANDLE = "wasifmahmood01/custom-waste-classification-dataset"
SOURCES = ("hf", "github", "kaggle")


def download_hf(dest: Path, repo_id: str, revision: str | None) -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision,
                             local_dir=dest)
    logger.info("Hugging Face dataset %s -> %s", repo_id, path)


def download_github(dest: Path) -> None:
    """Sparse, blob-filtered checkout of only ``DatasetFinal/`` at the pinned commit."""
    if dest.exists() and any(dest.iterdir()):
        logger.info("%s already exists, skipping", dest)
        return
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True)  # noqa: E731
        repo.mkdir()
        run("init", "-q")
        run("remote", "add", "origin", GITHUB_REPO)
        run("config", "core.sparseCheckout", "true")
        (repo / ".git" / "info" / "sparse-checkout").write_text(f"/{GITHUB_SUBDIR}/\n")
        run("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", GITHUB_COMMIT)
        run("checkout", "-q", "FETCH_HEAD")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(repo / GITHUB_SUBDIR), dest)
    logger.info("GitHub %s@%s/%s -> %s", GITHUB_REPO, GITHUB_COMMIT[:7], GITHUB_SUBDIR, dest)


def download_kaggle(dest: Path) -> None:
    import kagglehub

    if dest.exists() and any(dest.iterdir()):
        logger.info("%s already exists, skipping", dest)
        return
    cache = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    shutil.copytree(cache, dest)
    logger.info("Kaggle %s -> %s", KAGGLE_HANDLE, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=RAW_DIR)
    p.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    p.add_argument("--hf-repo", default=HF_REPO)
    p.add_argument("--hf-revision", default=None, help="Branch, tag or commit to pin.")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose)

    if "hf" in args.only:
        download_hf(args.data_dir / HF_DATASETS_DIR.name, args.hf_repo, args.hf_revision)
    if "github" in args.only:
        download_github(args.data_dir / RECYCLABLE_DIR.name)
    if "kaggle" in args.only:
        download_kaggle(args.data_dir / KAGGLE_WASTE_DIR.name)


if __name__ == "__main__":
    main()
