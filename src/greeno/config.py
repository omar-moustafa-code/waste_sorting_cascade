"""Project-wide constants and default locations.

Default directories can be overridden with environment variables, which keeps
the scripts portable between a local machine, Google Colab and Kaggle:

    GREENO_DATA_DIR      raw and cleaned datasets      (default: ./data)
    GREENO_MODELS_DIR    trained ``.keras`` models      (default: ./models)
    GREENO_RESULTS_DIR   tables, figures and logs       (default: ./results)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("GREENO_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR = Path(os.environ.get("GREENO_MODELS_DIR", PROJECT_ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("GREENO_RESULTS_DIR", PROJECT_ROOT / "results"))

# Where scripts/download_datasets.py puts each public dataset.
RAW_DIR = DATA_DIR / "raw"
HF_DATASETS_DIR = RAW_DIR / "waste_sorting_cascade_datasets"  # stages 1-2 (Hugging Face)
RECYCLABLE_DIR = RAW_DIR / "recyclable_labeled"               # stage 3 (GitHub)
KAGGLE_WASTE_DIR = RAW_DIR / "kaggle_waste"                   # stage 4 (Kaggle)

SEED = 42
ALPHA = 0.05

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"})
SPLIT_NAMES = frozenset({"train", "training", "val", "valid", "validation", "test", "testing"})


@dataclass(frozen=True)
class StageSpec:
    """Everything the cascade needs to know about one trained stage model.

    ``preprocessing`` must match how the model was trained:

    * ``"none"``     raw 0-255 pixels (Keras EfficientNet has scaling built in)
    * ``"rescale"``  ``x / 255``
    * ``"imagenet"`` ``(x / 255 - mean) / std`` (DenseNet ``preprocess_input``)
    * ``"xception"`` ``x / 127.5 - 1``          (Xception ``preprocess_input``)
    """

    number: int
    name: str
    model_file: str
    class_names: tuple[str, ...]
    preprocessing: str


# Class order MUST match the (alphabetical) order used during training.
STAGES: dict[int, StageSpec] = {
    1: StageSpec(1, "liquid", "stage1_liquid_efficientnetb0.keras",
                 ("liquid", "non liquid"), "none"),
    2: StageSpec(2, "multi_component", "stage2_multicomponent_efficientnetb0.keras",
                 ("multi", "single"), "none"),
    3: StageSpec(3, "recyclability", "stage3_recyclability_densenet121.keras",
                 ("non recyclable", "recyclable"), "imagenet"),
    4: StageSpec(4, "material", "stage4_material_xception.keras",
                 ("organic", "other", "paper", "plastic"), "xception"),
}

FINAL_CLASSES = ("liquid", "multi", "non recyclable", "organic", "other", "paper", "plastic")
