"""End-to-end external validation of the four-stage cascade.

Each image is routed through the cascade exactly as the deployed system does::

    stage 1  liquid?          yes -> "liquid"
    stage 2  multi-component? yes -> "multi"
    stage 3  recyclable?      no  -> "non recyclable"
    stage 4  material         -> organic / other / paper / plastic

Outputs (in ``--results-dir``):

* ``predictions_per_image.csv``        stage-wise predictions for every image
* ``external_validation_metrics.csv``  accuracy / macro P / R / F1 per stage
* ``confusion_matrices.png``, ``accuracy_per_stage.png``
* ``error_direction.csv``, ``per_class_accuracy.csv``, ``error_images.csv``,
  ``error_origin_heatmap.png``           first-failing-stage error analysis

The ground-truth Excel file must have six columns, in this order: image name,
liquid, component, recyclability, material, final category.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from greeno.cli import base_parser, save_table, setup_logging
from greeno.config import DATA_DIR, FINAL_CLASSES, SEED, STAGES
from greeno.io_utils import is_junk, resolve_dataset
from greeno.plotting import save_figure

try:  # optional: enables .avif images
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover
    pass

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
logger = logging.getLogger("greeno.external")

BATCH_SIZE = 32
LABEL_FIXES = {
    "mat": {"oragnic": "organic"},
    "rec": {"recycable": "recyclable", "non recycable": "non recyclable"},
    "fin": {"oragnic": "organic", "non recycable": "non recyclable"},
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def parse_args():
    p = base_parser(__doc__.split("\n")[0], "external_validation")
    p.add_argument("--images", type=Path, nargs="+",
                   default=[DATA_DIR / "raw" / "external_val.zip",
                            DATA_DIR / "raw" / "labeled_output.zip"],
                   help="Image folders and/or .zip archives to search for the listed images.")
    p.add_argument("--labels-xlsx", type=Path, default=DATA_DIR / "raw" / "true_labels.xlsx")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Ground truth and image matching
# --------------------------------------------------------------------------- #
def canonical_name(name: str) -> str:
    """Lower-case, normalise odd spaces, strip extensions and ' copy' suffixes."""
    s = unicodedata.normalize("NFKC", name).lower()
    s = re.sub(r"[\u202f\u00a0\s]+", " ", s).strip()
    while True:
        t = re.sub(r"\.(jpg|jpeg|png|webp|avif|web)$", "", s)
        t = re.sub(r"( - copy| copy)(\s*\(\d+\))?$", "", t).strip()
        if t == s:
            return s
        s = t


def load_ground_truth(xlsx: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx)
    df.columns = ["img", "liq", "comp", "rec", "mat", "fin"]
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip().str.lower()
    for col, fixes in LABEL_FIXES.items():
        df[col] = df[col].replace(fixes)
    df["key"] = df["img"].str.replace("\\", "/", regex=False).str.split("/").str[-1].str.lower()

    # Fill empty final categories from the stage labels.
    df.loc[df.fin.isna() & (df.liq == "liquid"), "fin"] = "liquid"
    df.loc[df.fin.isna() & (df.comp == "multi"), "fin"] = "multi"

    n0 = len(df)
    df = df.drop_duplicates("key").reset_index(drop=True)
    logger.info("%d rows -> %d after removing duplicate image names", n0, len(df))
    return df


def attach_paths(df: pd.DataFrame, image_roots: list[Path]) -> pd.DataFrame:
    index: dict[str, str] = {}
    for root in image_roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                p = Path(dirpath) / f
                if not is_junk(p, root):
                    index.setdefault(f.lower(), str(p))

    canon_index: dict[str, list[str]] = {}
    for k, v in index.items():
        canon_index.setdefault(canonical_name(k), []).append(v)

    df = df.copy()
    df["path"] = df["key"].map(index)  # pass 1: exact file name
    used = set(df.path.dropna())
    for i in df.index[df.path.isna()]:  # pass 2: other extension / " copy" suffix
        for cand in canon_index.get(canonical_name(df.at[i, "key"]), []):
            if cand not in used:
                df.at[i, "path"] = cand
                used.add(cand)
                break

    missing = df[df.path.isna()]
    logger.info("Matched %d / %d images", df.path.notna().sum(), len(df))
    if len(missing):
        logger.warning("Not found (%d), excluded: %s", len(missing), missing.img.tolist())
    return df[df.path.notna()].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def preprocess(arr: np.ndarray, mode: str) -> np.ndarray:
    """``arr``: (N, H, W, 3) float in 0..255. See ``config.StageSpec``."""
    if mode == "rescale":
        return arr / 255.0
    if mode == "imagenet":
        return (arr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    if mode == "xception":
        return arr / 127.5 - 1.0
    return arr


def to_probs(out: np.ndarray) -> np.ndarray:
    """Turn sigmoid / logit / softmax outputs into (N, n_classes) probabilities."""
    out = np.asarray(out, dtype="float64")
    if out.ndim == 1:
        out = out[:, None]
    if out.shape[1] == 1:  # sigmoid output
        p = out if (out.min() >= 0 and out.max() <= 1) else 1 / (1 + np.exp(-out))
        return np.hstack([1 - p, p])
    if out.min() < 0 or out.max() > 1 or not np.allclose(out.sum(1), 1, atol=1e-3):
        e = np.exp(out - out.max(1, keepdims=True))
        out = e / e.sum(1, keepdims=True)
    return out


def load_image(path: str, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA").convert("RGB").resize(size),
                      dtype="float32")


def predict_stage(model, paths: list[str], mode: str) -> np.ndarray:
    _, h, w, _ = model.input_shape
    h, w = h or 224, w or 224
    preds = []
    for i in range(0, len(paths), BATCH_SIZE):
        batch = np.stack([load_image(p, (w, h)) for p in paths[i:i + BATCH_SIZE]])
        preds.append(to_probs(model.predict(preprocess(batch, mode).astype("float32"),
                                            verbose=0)))
    return np.vstack(preds)


def route(liq: str, comp: str, rec: str, mat: str) -> str:
    """The cascade's routing rule, applied to labels or to predictions."""
    if liq == "liquid":
        return "liquid"
    if comp == "multi":
        return "multi"
    if rec == "non recyclable":
        return "non recyclable"
    return mat


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def stage_metrics(df: pd.DataFrame, out: Path) -> None:
    df["t1"] = df.liq
    df["t2"] = df.comp.where(df.liq == "non liquid")
    df["t3"] = df.rec.where((df.liq == "non liquid") & (df.comp == "single"))
    df["t4"] = df.mat.where((df.liq == "non liquid") & (df.comp == "single")
                            & (df.rec == "recyclable"))
    df["t_final"] = df.fin

    stages = [("Stage 1: Liquid", "t1", "pred1", list(STAGES[1].class_names)),
              ("Stage 2: Multi-component", "t2", "pred2", list(STAGES[2].class_names)),
              ("Stage 3: Recyclability", "t3", "pred3", list(STAGES[3].class_names)),
              ("Stage 4: Waste type", "t4", "pred4", list(STAGES[4].class_names)),
              ("End-to-end pipeline", "t_final", "pred_final", list(FINAL_CLASSES))]

    rows, reports = [], []
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.ravel()
    for ax, (name, t, p, labels) in zip(axes, stages):
        d = df[df[t].notna()]
        y, yp = d[t], d[p]
        rows.append({"stage": name, "n_images": len(d),
                     "accuracy": accuracy_score(y, yp),
                     "precision_macro": precision_score(y, yp, average="macro", zero_division=0),
                     "recall_macro": recall_score(y, yp, average="macro", zero_division=0),
                     "f1_macro": f1_score(y, yp, average="macro", zero_division=0)})
        rep = classification_report(y, yp, labels=labels, zero_division=0)
        reports.append(f"===== {name} =====\n{rep}")
        cm = confusion_matrix(y, yp, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                    yticklabels=labels, ax=ax)
        ax.set_title(f"{name} (n={len(d)})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=45)
    axes[-1].axis("off")
    fig.tight_layout()
    save_figure(fig, out / "confusion_matrices.png", dpi=150)

    logger.info("\n%s", "\n".join(reports))
    (out / "classification_reports.txt").write_text("\n".join(reports))
    results = pd.DataFrame(rows).set_index("stage").round(4)
    logger.info("External validation metrics:\n%s", results)
    save_table(results, out / "external_validation_metrics.csv", index=True)

    # Accuracy per stage vs. end-to-end
    accs = results["accuracy"].to_numpy()
    ns = results["n_images"].to_numpy()
    colors = ["#4C72B0"] * 4 + ["#C44E52"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([n.replace(": ", ":\n") for n in results.index], accs, color=colors)
    for b, a, n in zip(bars, accs, ns):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.1%}\n(n={n})", ha="center")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("External validation: accuracy per stage vs. end-to-end")
    fig.tight_layout()
    save_figure(fig, out / "accuracy_per_stage.png", dpi=150)


def error_analysis(df: pd.DataFrame, out: Path, n_boot: int = 5000) -> None:
    d = df.copy()
    cols = ["liq", "comp", "rec", "mat", "pred1", "pred2", "pred3", "pred4"]
    d[cols] = d[cols].astype("object").fillna("")
    d["true_final"] = [route(*r) for r in d[["liq", "comp", "rec", "mat"]].values]
    d["pred_final"] = [route(*r) for r in d[["pred1", "pred2", "pred3", "pred4"]].values]
    correct = d.true_final == d.pred_final

    stages = [("S1", "liq", "pred1"), ("S2", "comp", "pred2"),
              ("S3", "rec", "pred3"), ("S4", "mat", "pred4")]

    def first_error(r):
        if r.true_final == r.pred_final:
            return pd.Series(["correct", ""])
        for s, t, p in stages:
            if r[t] != r[p]:
                return pd.Series([s, f"{r[t]} -> {r[p]}"])
        return pd.Series(["unknown", ""])

    d[["err_stage", "err_type"]] = d.apply(first_error, axis=1)

    direction = d[~correct].groupby(["err_stage", "err_type"]).size().rename("n").reset_index()
    direction["pct_of_errors"] = (100 * direction.n / direction.n.sum()).round(1)
    logger.info("Error direction:\n%s", direction.to_string(index=False))
    logger.info("Where each true class fails:\n%s",
                pd.crosstab(d.true_final, d.err_stage, margins=True))

    rng = np.random.default_rng(SEED)
    rows = []
    for c, g in d.groupby("true_final"):
        ok = (g.true_final == g.pred_final).to_numpy()
        boot = rng.choice(ok, (n_boot, len(ok))).mean(axis=1)
        rows.append([c, len(ok), ok.mean(), *np.percentile(boot, [2.5, 97.5])])
    per_class = pd.DataFrame(rows, columns=["class", "n", "accuracy", "ci_low", "ci_high"])
    logger.info("Per-class accuracy (bootstrap 95%% CI):\n%s", per_class.round(3))
    logger.info("End-to-end: %.4f (%d/%d)", correct.mean(), correct.sum(), len(d))

    if (~correct).any():
        heat = pd.crosstab(d[~correct].true_final, d[~correct].err_stage)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(heat, annot=True, fmt="d", cmap="Reds", ax=ax)
        ax.set_title("Where errors start, by true class")
        ax.set_xlabel("First failing stage")
        ax.set_ylabel("True class")
        fig.tight_layout()
        save_figure(fig, out / "error_origin_heatmap.png", dpi=300)

    save_table(direction, out / "error_direction.csv")
    save_table(per_class, out / "per_class_accuracy.csv")
    errors = d[~correct].assign(file=d[~correct].path.map(os.path.basename))
    save_table(errors[["file", "true_final", "pred_final", "err_stage", "err_type"]]
               .sort_values(["err_stage", "err_type"]), out / "error_images.csv")


def main():
    args = parse_args()
    setup_logging(args.verbose)
    import tensorflow as tf

    roots = [resolve_dataset(p, DATA_DIR / "extracted" / p.stem) for p in args.images]
    df = attach_paths(load_ground_truth(args.labels_xlsx), roots)
    paths = df.path.tolist()

    for spec in STAGES.values():
        model = tf.keras.models.load_model(args.models_dir / spec.model_file, compile=False)
        probs = predict_stage(model, paths, spec.preprocessing)
        if probs.shape[1] != len(spec.class_names):
            raise RuntimeError(f"Stage {spec.number}: model outputs {probs.shape[1]} classes "
                               f"but {len(spec.class_names)} class names are configured")
        labels = [spec.class_names[i] for i in probs.argmax(1)]
        df[f"pred{spec.number}"] = labels
        logger.info("Stage %d done | prediction counts: %s", spec.number,
                    pd.Series(labels).value_counts().to_dict())

    # Sanity check for stage 4's class order: true material vs. predicted material.
    d = df[(df.liq == "non liquid") & (df.comp == "single") & (df.rec == "recyclable")]
    logger.info("Stage 4 sanity check (true vs. predicted material):\n%s",
                pd.crosstab(d.mat, d.pred4))

    df["pred_final"] = [route(*r) for r in df[["pred1", "pred2", "pred3", "pred4"]].values]
    stage_metrics(df, args.results_dir)
    save_table(df, args.results_dir / "predictions_per_image.csv")
    error_analysis(df, args.results_dir)


if __name__ == "__main__":
    main()
