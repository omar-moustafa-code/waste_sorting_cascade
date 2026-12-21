"""File-system helpers: archive extraction and image discovery."""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Iterator
from pathlib import Path

from greeno.config import IMAGE_EXTENSIONS, SPLIT_NAMES

logger = logging.getLogger(__name__)


def is_junk(path: Path, root: Path | None = None) -> bool:
    """True for OS metadata (``.DS_Store``, ``._*``, ``__MACOSX``, hidden folders).

    Hidden folders are only checked below ``root`` so that datasets stored in,
    e.g., ``~/.cache/kagglehub`` are not discarded.
    """
    path = Path(path)
    parts = path.relative_to(root).parts if root is not None else path.parts[-1:]
    return path.name.startswith(".") or "__MACOSX" in parts or any(
        p.startswith(".") for p in parts[:-1]
    )


def is_image_file(path: Path, root: Path | None = None) -> bool:
    return (
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not is_junk(path, root)
    )


def iter_images(root: Path) -> Iterator[Path]:
    """Yield every image under ``root`` in a deterministic (sorted) order."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if is_image_file(path, root):
            yield path


def resolve_dataset(source: Path, extract_to: Path) -> Path:
    """Return a directory for ``source``.

    ``source`` may already be a directory, or a ``.zip`` archive. An archive is
    extracted once into ``extract_to`` and reused on later runs.
    """
    source = Path(source)
    if source.is_dir():
        return source
    if source.suffix.lower() != ".zip" or not source.is_file():
        raise FileNotFoundError(f"Dataset not found (expected a directory or .zip): {source}")

    extract_to = Path(extract_to)
    marker = extract_to / ".extracted"
    if not marker.exists():
        logger.info("Extracting %s -> %s", source, extract_to)
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(extract_to)
        marker.touch()
    return extract_to


def find_dir_containing(root: Path, *children: str) -> Path:
    """Find the shallowest directory under ``root`` that contains all ``children``."""
    root = Path(root)
    candidates = [root, *(p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts)]
    for directory in sorted(candidates, key=lambda p: (len(p.parts), str(p))):
        if all((directory / child).is_dir() for child in children):
            return directory
    raise FileNotFoundError(f"No directory under {root} contains {list(children)}")


def split_and_class(path: Path, root: Path) -> tuple[str, str]:
    """Infer ``(split, class)`` from ``root/[split/]class/image`` layouts."""
    parts = Path(path).relative_to(root).parts
    split = next((p for p in parts[:-1] if p.lower() in SPLIT_NAMES), "none")
    return split, Path(path).parent.name


def collect_labelled_images(root: Path) -> list[tuple[Path, str]]:
    """List ``(image, class)`` where the class is the image's parent folder.

    Works for both ``root/<split>/<class>/img`` and ``root/<class>/img``; images
    sitting directly inside a split folder are skipped.
    """
    out = []
    for path in iter_images(root):
        cls = path.parent.name
        if cls.lower() in SPLIT_NAMES or path.parent == Path(root):
            continue
        out.append((path, cls))
    return out


def unwrap_single_dir(root: Path) -> Path:
    """Descend through wrapper folders (``archive/dataset/...``) that hold nothing else."""
    root = Path(root)
    while True:
        entries = [p for p in root.iterdir() if not is_junk(p, root) and p.name != "__MACOSX"]
        if len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        else:
            return root
