import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_external_validation.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("evaluate_external_validation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("raw, expected", [
    ("IMG_01.JPG", "img_01"),
    ("bottle copy.jpg", "bottle"),
    ("bottle - copy (2).png", "bottle"),
    ("can\u00a0 1.jpeg.webp", "can 1"),
])
def test_canonical_name(ev, raw, expected):
    assert ev.canonical_name(raw) == expected


@pytest.mark.parametrize("labels, expected", [
    (("liquid", "single", "recyclable", "paper"), "liquid"),
    (("non liquid", "multi", "recyclable", "paper"), "multi"),
    (("non liquid", "single", "non recyclable", "paper"), "non recyclable"),
    (("non liquid", "single", "recyclable", "plastic"), "plastic"),
])
def test_route(ev, labels, expected):
    assert ev.route(*labels) == expected


def test_to_probs_sigmoid_and_logits(ev):
    probs = ev.to_probs(np.array([[0.2], [0.9]]))
    assert np.allclose(probs, [[0.8, 0.2], [0.1, 0.9]])
    logits = ev.to_probs(np.array([[2.0, -1.0, 0.0]]))
    assert np.allclose(logits.sum(1), 1) and logits.argmax() == 0


def test_preprocess_modes(ev):
    x = np.full((1, 2, 2, 3), 255.0)
    assert np.allclose(ev.preprocess(x, "xception"), 1.0)
    assert np.allclose(ev.preprocess(x, "rescale"), 1.0)
    assert np.allclose(ev.preprocess(x, "none"), 255.0)
