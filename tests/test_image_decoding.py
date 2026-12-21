"""Regression tests for image decoding (needs TensorFlow; skipped otherwise)."""

import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from greeno.keras_utils import (  # noqa: E402
    is_decodable_image,
    load_image_uint8,
    path_dataset,
    read_rgb,
)


@pytest.fixture()
def images(tmp_path):
    rng = np.random.default_rng(0)
    rgb = (rng.random((40, 30, 3)) * 255).astype("uint8")
    paths = {}
    paths["jpeg"] = tmp_path / "a.jpg"
    Image.fromarray(rgb).save(paths["jpeg"], quality=90)
    paths["png_rgba"] = tmp_path / "b.png"
    Image.fromarray(np.dstack([rgb, np.full((40, 30), 128, "uint8")])).save(paths["png_rgba"])
    paths["webp_rgba"] = tmp_path / "c.webp"  # rejected by tf.io.decode_image
    Image.fromarray(np.dstack([rgb, np.full((40, 30), 128, "uint8")])).save(paths["webp_rgba"])
    paths["png_palette"] = tmp_path / "d.png"
    pal = Image.fromarray(rgb).convert("P")
    pal.info["transparency"] = 0
    pal.save(paths["png_palette"])
    paths["empty"] = tmp_path / "e.jpg"
    paths["empty"].write_bytes(b"")
    return paths


def test_every_format_decodes_to_rgb(images):
    for kind in ("jpeg", "png_rgba", "webp_rgba", "png_palette"):
        img = read_rgb(images[kind])
        assert img.shape == (40, 30, 3) and img.dtype == np.uint8, kind
        assert is_decodable_image(images[kind])
    assert not is_decodable_image(images["empty"])


def test_jpeg_inputs_identical_to_tensorflow_pipeline(images):
    p = str(images["jpeg"])
    expected = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    expected = tf.cast(tf.round(tf.image.resize(expected, (16, 16))), tf.uint8).numpy()
    np.testing.assert_array_equal(load_image_uint8(p, (16, 16)), expected)


def test_path_dataset_decodes_mixed_formats(images):
    paths = np.array([str(images[k]) for k in ("jpeg", "png_rgba", "webp_rgba", "png_palette")])
    ds = path_dataset(paths, np.zeros(len(paths)), (16, 16), batch_size=4, training=False)
    x, y = next(iter(ds))
    assert x.shape == (4, 16, 16, 3) and y.shape == (4,)
