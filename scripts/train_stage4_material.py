"""Stage 4: material type - organic / other / paper / plastic (Xception).

1. Remaps the nine classes of the de-duplicated Kaggle "Custom Waste
   Classification" dataset into four (paper, plastic, organic, other).
2. Loads the 9-class Xception fine-tuned in the first thesis phase, replaces its
   head with a 4-way softmax and fine-tunes the last 15 layers with class
   weights, early stopping and LR reduction.
3. Reports validation accuracy, classification report and confusion matrix.
4. Saves ``stage4_material_xception.keras``.

Expected data layout (``test/`` is used as the validation split)::

    <data>/.../train/<nine kaggle classes>/*.jpg
    <data>/.../test/<nine kaggle classes>/*.jpg
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from greeno.cli import base_parser, setup_logging
from greeno.config import DATA_DIR, MODELS_DIR, STAGES
from greeno.io_utils import find_dir_containing, resolve_dataset
from greeno.plotting import plot_confusion_matrix, save_figure

logger = logging.getLogger("greeno.stage4")

IMG_SIZE = (299, 299)
SPEC = STAGES[4]

CLASS_MAPPING = {
    "paper waste": "Paper",
    "plastic waste": "Plastic",
    "organic waste": "Organic",
    "E-waste": "Other",
    "automobile wastes": "Other",
    "battery waste": "Other",
    "glass waste": "Other",
    "light bulbs": "Other",
    "metal waste": "Other",
}
NEW_CLASSES = ["Paper", "Plastic", "Organic", "Other"]


def parse_args():
    p = base_parser(__doc__.split("\n")[0], "stage4_material")
    p.add_argument("--data", type=Path, default=DATA_DIR / "clean_datasets" / "kaggle_waste.zip",
                   help="De-duplicated Kaggle waste dataset (directory or .zip).")
    p.add_argument("--base-model", type=Path, default=MODELS_DIR / "xception_finetuned.keras",
                   help="9-class Xception fine-tuned in the first project phase.")
    p.add_argument("--remapped-dir", type=Path, default=DATA_DIR / "splits" / "material_4class",
                   help="Where the 4-class copy of the dataset is written.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--trainable-layers", type=int, default=15)
    return p.parse_args()


def remap_dataset(src_dir: Path, dst_dir: Path) -> None:
    """Copy images into the four new class folders (flat, by file name)."""
    for cls in NEW_CLASSES:
        (dst_dir / cls).mkdir(parents=True, exist_ok=True)
    overwritten = 0
    for old_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        new_class = CLASS_MAPPING.get(old_dir.name)
        if new_class is None:
            logger.warning("Skipping unmapped class folder: %s", old_dir.name)
            continue
        for img in sorted(old_dir.iterdir()):
            dst = dst_dir / new_class / img.name
            overwritten += dst.exists()
            try:
                shutil.copy(img, dst)
            except OSError as exc:
                logger.warning("Could not copy %s: %s", img, exc)
    if overwritten:
        logger.warning("%d files in %s shared a name within a merged class and were "
                       "overwritten (behaviour of the original experiment).", overwritten, dst_dir)
    for cls in NEW_CLASSES:
        logger.info("%s/%s: %d images", dst_dir.name, cls, len(list((dst_dir / cls).iterdir())))


def main():
    args = parse_args()
    setup_logging(args.verbose)

    root = resolve_dataset(args.data, DATA_DIR / "extracted" / "kaggle_waste")
    base = find_dir_containing(root, "train", "test")
    logger.info("Kaggle classes: %s", sorted(p.name for p in (base / "train").iterdir()))

    train_dir, val_dir = args.remapped_dir / "train", args.remapped_dir / "val"
    if not train_dir.exists():
        remap_dataset(base / "train", train_dir)
        remap_dataset(base / "test", val_dir)
    else:
        logger.info("Remapped dataset already exists at %s, reusing it.", args.remapped_dir)

    train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input,
                                       rotation_range=30, zoom_range=0.2, horizontal_flip=True)
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    flow = {"target_size": IMG_SIZE, "batch_size": args.batch_size, "class_mode": "categorical"}
    train_gen = train_datagen.flow_from_directory(train_dir, shuffle=True, **flow)
    val_gen = val_datagen.flow_from_directory(val_dir, shuffle=False, **flow)
    class_order = list(train_gen.class_indices)
    logger.info("Class indices: %s", train_gen.class_indices)
    if [c.lower() for c in class_order] != list(SPEC.class_names):
        raise RuntimeError(f"Class order {class_order} does not match {SPEC.class_names}")

    # Replace the 9-class head with a 4-class softmax.
    model = load_model(args.base_model)
    logger.info("Loaded base model %s", args.base_model)
    new_output = Dense(len(NEW_CLASSES), activation="softmax",
                       name="output_4class")(model.layers[-2].output)
    model_4class = Model(inputs=model.input, outputs=new_output)
    for layer in model_4class.layers[:-args.trainable_layers]:
        layer.trainable = False
    model_4class.compile(optimizer=Adam(learning_rate=1e-4), loss="categorical_crossentropy",
                         metrics=["accuracy"])

    y_train = train_gen.classes
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(cw)}
    logger.info("Class weights: %s", class_weights)

    callbacks = [EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                 ReduceLROnPlateau(monitor="val_loss", patience=2)]
    model_4class.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
                     class_weight=class_weights, callbacks=callbacks)

    val_gen.reset()
    y_pred = np.argmax(model_4class.predict(val_gen), axis=1)
    y_true = val_gen.classes
    logger.info("Validation accuracy: %.2f%%", 100 * accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, target_names=class_order)
    logger.info("\n%s", report)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "validation_classification_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_confusion_matrix(confusion_matrix(y_true, y_pred), class_order, ax,
                          "4-Class Confusion Matrix", xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    save_figure(fig, args.results_dir / "confusion_matrix_validation.png")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / SPEC.model_file
    model_4class.save(model_path)
    logger.info("Model saved to %s", model_path)
    load_model(model_path).summary(print_fn=logger.debug)


if __name__ == "__main__":
    main()
