"""Stage 3: recyclable vs. non-recyclable (DenseNet121).

1. Stratified 70/15/15 train/val/test split of the de-duplicated
   ``recyclable_labeled`` dataset (folder names containing "non" are mapped
   to ``non_recyclable``, everything else to ``recyclable``).
2. Phase 1: frozen backbone, class-weighted training.
3. Phase 2: fine-tune the last 60 backbone layers at a lower learning rate.
4. Test-set classification report and confusion matrix.
5. Saves ``stage3_recyclability_densenet121.keras``.

Expected data layout (split levels such as ``train/`` are optional and ignored)::

    <data>/[split/]<recyclable class folder>/*.jpg       e.g. Recyclables/
    <data>/[split/]<non-recyclable class folder>/*.jpg   e.g. Non-Recyclables/
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from greeno.cli import base_parser, save_table, setup_logging
from greeno.config import DATA_DIR, SEED, STAGES
from greeno.io_utils import collect_labelled_images, resolve_dataset
from greeno.plotting import plot_confusion_matrix, save_figure

logger = logging.getLogger("greeno.stage3")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["non_recyclable", "recyclable"]
SPEC = STAGES[3]


def parse_args():
    p = base_parser(__doc__.split("\n")[0], "stage3_recyclability")
    p.add_argument("--data", type=Path,
                   default=DATA_DIR / "clean_datasets" / "recyclable_labeled.zip",
                   help="De-duplicated class-folder dataset (directory or .zip).")
    p.add_argument("--split-dir", type=Path, default=DATA_DIR / "splits" / "recyclability",
                   help="Where the train/val/test split is materialised (reused if present).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-frozen", type=int, default=5)
    p.add_argument("--epochs-finetune", type=int, default=5)
    p.add_argument("--finetune-layers", type=int, default=60)
    p.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    return p.parse_args()


def binary_label(folder_name: str) -> str:
    return "non_recyclable" if "non" in folder_name.lower() else "recyclable"


def make_split(dataset_dir: Path, split_root: Path) -> None:
    if split_root.exists():
        logger.info("Split already exists at %s, reusing it.", split_root)
        return
    # Class = the image's parent folder; any train/val/test level above it is ignored.
    data = [(str(f), binary_label(cls)) for f, cls in collect_labelled_images(dataset_dir)]
    df_all = pd.DataFrame(data, columns=["filepath", "label"])
    logger.info("Full dataset distribution:\n%s", df_all["label"].value_counts())

    train_df, temp_df = train_test_split(df_all, test_size=0.30, stratify=df_all["label"],
                                         random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"],
                                       random_state=SEED)
    logger.info("Split sizes - train: %d | val: %d | test: %d",
                len(train_df), len(val_df), len(test_df))

    for name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        for label in CLASS_NAMES:
            (split_root / name / label).mkdir(parents=True, exist_ok=True)
        for row in split_df.itertuples():
            src = Path(row.filepath)
            shutil.copy2(src, split_root / name / row.label / src.name)
        save_table(split_df, split_root / f"{name}_manifest.csv")


def build_model(weights):
    base = DenseNet121(weights=weights, include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False
    inputs = Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-4), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model, base


def main():
    args = parse_args()
    setup_logging(args.verbose)
    dataset_dir = resolve_dataset(args.data, DATA_DIR / "extracted" / "recyclable_labeled")
    make_split(dataset_dir, args.split_dir)

    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input,
                                       rotation_range=20, width_shift_range=0.1,
                                       height_shift_range=0.1, zoom_range=0.15,
                                       horizontal_flip=True)
    eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    flow = {"target_size": IMG_SIZE, "batch_size": args.batch_size, "class_mode": "binary"}
    train_gen = train_datagen.flow_from_directory(args.split_dir / "train", seed=SEED,
                                                  shuffle=True, **flow)
    val_gen = eval_datagen.flow_from_directory(args.split_dir / "val", seed=SEED,
                                               shuffle=False, **flow)
    test_gen = eval_datagen.flow_from_directory(args.split_dir / "test", shuffle=False, **flow)
    if train_gen.class_indices != {c: i for i, c in enumerate(CLASS_NAMES)}:
        raise RuntimeError(f"Unexpected class order: {train_gen.class_indices}")

    cw = compute_class_weight("balanced", classes=np.unique(train_gen.classes),
                              y=train_gen.classes)
    class_weights = {i: float(w) for i, w in enumerate(cw)}
    logger.info("Class weights: %s", class_weights)

    model, base = build_model(None if args.weights == "none" else args.weights)
    callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                 ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.3)]

    logger.info("=== Phase 1: feature extraction ===")
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs_frozen,
                   class_weight=class_weights, callbacks=callbacks)

    logger.info("=== Phase 2: fine-tuning last %d layers ===", args.finetune_layers)
    for layer in base.layers[-args.finetune_layers:]:
        layer.trainable = True
    model.compile(optimizer=Adam(learning_rate=1e-5), loss="binary_crossentropy",
                  metrics=["accuracy"])
    h2 = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs_finetune,
                   class_weight=class_weights, callbacks=callbacks)

    history = pd.concat([pd.DataFrame(h1.history).assign(phase="frozen"),
                         pd.DataFrame(h2.history).assign(phase="finetune")], ignore_index=True)
    save_table(history, args.results_dir / "training_history.csv")

    test_gen.reset()
    test_preds = (model.predict(test_gen) > 0.5).astype(int).ravel()
    test_true = test_gen.classes
    report = classification_report(test_true, test_preds, target_names=CLASS_NAMES)
    logger.info("Test set results:\n%s", report)
    (args.results_dir / "test_classification_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_confusion_matrix(confusion_matrix(test_true, test_preds), CLASS_NAMES, ax,
                          "DenseNet121 - Test Confusion Matrix")
    fig.tight_layout()
    save_figure(fig, args.results_dir / "confusion_matrix_test.png")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.models_dir / SPEC.model_file)
    logger.info("Model saved to %s", args.models_dir / SPEC.model_file)


if __name__ == "__main__":
    main()
