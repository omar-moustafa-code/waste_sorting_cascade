"""TensorFlow / Keras data pipelines and model builders shared by the stages."""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models
from tqdm.auto import tqdm

AUTOTUNE = tf.data.AUTOTUNE

BACKBONES: dict[str, Callable[..., tf.keras.Model]] = {
    "MobileNetV2": tf.keras.applications.MobileNetV2,
    "EfficientNetB0": tf.keras.applications.EfficientNetB0,
    "ResNet50V2": tf.keras.applications.ResNet50V2,
    "DenseNet121": tf.keras.applications.DenseNet121,
    "Xception": tf.keras.applications.Xception,
}


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
# JPEGs are decoded by TensorFlow, so model inputs are bit-identical to the
# original experiments (Pillow's JPEG decoder differs by a few intensity levels).
# Every other format is decoded by Pillow: TensorFlow's decoder rejects WebP with
# transparency and can crash on PNG/WebP when other imaging libraries are loaded
# in the same process. PNG pixels are identical either way (lossless). Both paths
# drop alpha and ignore EXIF orientation, like ``decode_image(channels=3)``.
def _is_jpeg(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff"


def _pil_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        if im.mode == "P":  # palette images: resolve transparency before dropping it
            im = im.convert("RGBA")
        return np.asarray(im.convert("RGB"))


def read_rgb(path: str | Path) -> np.ndarray:
    """Decode an image file to an ``(H, W, 3)`` ``uint8`` array."""
    data = Path(path).read_bytes()
    if _is_jpeg(data):
        return tf.io.decode_jpeg(data, channels=3).numpy()
    return _pil_rgb(data)


def is_decodable_image(path: str | Path) -> bool:
    """True if ``path`` decodes into a non-empty RGB image."""
    try:
        if Path(path).stat().st_size == 0:
            return False
        img = read_rgb(path)
        return img.ndim == 3 and img.shape[0] > 0 and img.shape[1] > 0
    except Exception:  # noqa: BLE001 - any decode failure means "unreadable"
        return False


def load_image_uint8(path: str | Path, img_size: tuple[int, int]) -> np.ndarray:
    img = tf.image.resize(read_rgb(path), img_size)
    return tf.cast(tf.round(img), tf.uint8).numpy()


def load_images_to_array(paths: Sequence[str | Path], img_size: tuple[int, int],
                         workers: int = 8) -> np.ndarray:
    """Decode and resize all images into one ``uint8`` array ``(N, H, W, 3)``."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        images = list(tqdm(ex.map(lambda p: load_image_uint8(p, img_size), paths),
                           total=len(paths), desc="Loading images"))
    return np.stack(images)


def array_dataset(x: np.ndarray, y: np.ndarray, batch_size: int,
                  training: bool) -> tf.data.Dataset:
    """In-memory dataset; pixels are cast to float32 in the 0-255 range."""
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype("float32")))
    if training:
        ds = ds.shuffle(len(x), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda a, b: (tf.cast(a, tf.float32), b),
                                  num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def path_dataset(paths: np.ndarray, labels: np.ndarray, img_size: tuple[int, int],
                 batch_size: int, training: bool, seed: int = 0) -> tf.data.Dataset:
    """Streaming dataset that decodes images from disk on the fly."""

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.cond(
            tf.strings.substr(raw, 0, 3) == b"\xff\xd8\xff",
            lambda: tf.io.decode_jpeg(raw, channels=3),
            lambda: tf.numpy_function(_pil_rgb, [raw], tf.uint8),
        )
        img.set_shape((None, None, 3))
        img = tf.image.resize(img, img_size)
        img.set_shape((*img_size, 3))
        return img, tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return ds.map(_load, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_frozen_binary_classifier(backbone: str, img_size: tuple[int, int],
                                   preprocessing: layers.Layer | None = None,
                                   weights: str | None = "imagenet") -> tf.keras.Model:
    """Frozen ImageNet backbone + light augmentation + small sigmoid head.

    ``preprocessing`` is placed right after the input (e.g. ``Rescaling`` or a
    ``Lambda`` wrapping the backbone's ``preprocess_input``). Pass ``None`` for
    EfficientNet, which expects raw 0-255 pixels.
    """
    base = BACKBONES[backbone](input_shape=(*img_size, 3), include_top=False, weights=weights)
    base.trainable = False
    stack = [layers.Input((*img_size, 3))]
    if preprocessing is not None:
        stack.append(preprocessing)
    stack += [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ]
    model = models.Sequential(stack)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def reset_session(seed: int) -> None:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
