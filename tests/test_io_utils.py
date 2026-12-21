import zipfile
from pathlib import Path

from PIL import Image

from greeno.io_utils import (
    collect_labelled_images,
    find_dir_containing,
    iter_images,
    resolve_dataset,
    split_and_class,
    unwrap_single_dir,
)


def _img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)


def test_iter_images_skips_junk(tmp_path):
    _img(tmp_path / "a" / "x.jpg")
    _img(tmp_path / "__MACOSX" / "a" / "._x.jpg")
    _img(tmp_path / ".hidden" / "y.jpg")
    (tmp_path / "a" / "notes.txt").write_text("not an image")
    assert [p.name for p in iter_images(tmp_path)] == ["x.jpg"]


def test_iter_images_allows_hidden_parent_of_root(tmp_path):
    root = tmp_path / ".cache" / "dataset"
    _img(root / "cls" / "x.png")
    assert len(list(iter_images(root))) == 1


def test_split_and_class(tmp_path):
    assert split_and_class(tmp_path / "train" / "paper" / "1.jpg", tmp_path) == ("train", "paper")
    assert split_and_class(tmp_path / "paper" / "1.jpg", tmp_path) == ("none", "paper")


def test_collect_labelled_images(tmp_path):
    _img(tmp_path / "train" / "multi" / "1.jpg")
    _img(tmp_path / "test" / "single" / "2.jpg")
    _img(tmp_path / "train" / "3.jpg")  # directly in a split folder: skipped
    labels = sorted(c for _, c in collect_labelled_images(tmp_path))
    assert labels == ["multi", "single"]


def test_resolve_dataset_zip_and_unwrap(tmp_path):
    src = tmp_path / "src"
    _img(src / "wrapper" / "train" / "a" / "1.jpg")
    _img(src / "wrapper" / "test" / "a" / "2.jpg")
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in src.rglob("*.jpg"):
            z.write(p, p.relative_to(src))
    root = resolve_dataset(archive, tmp_path / "out")
    assert unwrap_single_dir(root).name == "wrapper"
    assert find_dir_containing(root, "train", "test").name == "wrapper"
