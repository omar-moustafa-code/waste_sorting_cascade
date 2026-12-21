"""Stage 1: liquid vs. non-liquid.

1. Repeated stratified k-fold CV comparing frozen ImageNet backbones
   (MobileNetV2 vs. EfficientNetB0 by default).
2. Fold-level t-intervals, class-wise bootstrap CIs on out-of-fold predictions,
   exact McNemar tests and bootstrap CIs on accuracy differences.
3. Out-of-fold confusion matrices.
4. Final EfficientNetB0 trained on all data and saved as
   ``stage1_liquid_efficientnetb0.keras`` (plus ``class_names.json``).

Expected data layout (``train/`` and other split levels are optional and
ignored; this is the layout of the published ``stage1_liquid`` dataset)::

    <data>/[split/]liquid/*.jpg
    <data>/[split/]non_liquid/*.jpg
"""

from __future__ import annotations

import json
import logging
import time
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import RepeatedStratifiedKFold

from greeno.cli import base_parser, save_table, setup_logging
from greeno.config import DATA_DIR, HF_DATASETS_DIR, SEED, STAGES
from greeno.io_utils import collect_labelled_images, resolve_dataset
from greeno.keras_utils import (
    array_dataset,
    build_frozen_binary_classifier,
    is_decodable_image,
    load_images_to_array,
    reset_session,
)
from greeno.metrics import format_interval, mcnemar_exact, percentile_interval, t_interval
from greeno.plotting import plot_confusion_matrix, save_figure

logger = logging.getLogger("greeno.stage1")

IMG_SIZE = (224, 224)
PREPROCESS = {
    "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input,
}
FINAL_ARCH = "EfficientNetB0"
SPEC = STAGES[1]


def parse_args():
    p = base_parser(__doc__.split("\n")[0], "stage1_liquid")
    p.add_argument("--data", type=Path, default=HF_DATASETS_DIR / "stage1_liquid",
                   help="Class-folder dataset (directory or .zip); split folders are ignored.")
    p.add_argument("--archs", nargs="+", default=list(PREPROCESS), choices=list(PREPROCESS))
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--final-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (class-wise CIs).")
    p.add_argument("--n-boot-diff", type=int, default=5000,
                   help="Bootstrap resamples (accuracy differences).")
    p.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    p.add_argument("--skip-cv", action="store_true", help="Only train the final model.")
    p.add_argument("--skip-final", action="store_true", help="Only run cross-validation.")
    return p.parse_args()


def load_dataset(data_dir: Path):
    files = collect_labelled_images(data_dir)
    class_names = sorted({c for _, c in files})
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    paths, labels, bad = [], [], []
    for path, cname in files:
        if is_decodable_image(path):
            paths.append(str(path))
            labels.append(class_to_idx[cname])
        else:
            bad.append(str(path))
    labels = np.array(labels)
    logger.info("Classes: %s | valid samples per class: %s", class_names, np.bincount(labels))
    if bad:
        logger.warning("Skipped %d unreadable file(s):\n  %s", len(bad), "\n  ".join(bad))
    return np.array(paths), labels, class_names


def cross_validate(args, x, y, class_names):
    weights = None if args.weights == "none" else args.weights
    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats,
                                   random_state=SEED)
    splits = list(rskf.split(x, y))
    fold_rows = []
    oof = {a: np.full((args.n_repeats, len(y)), -1) for a in args.archs}

    for arch in args.archs:
        for i, (tr, te) in enumerate(splits):
            t0 = time.time()
            rep = i // args.n_splits
            reset_session(1000 + i)
            model = build_frozen_binary_classifier(
                arch, IMG_SIZE, tf.keras.layers.Lambda(PREPROCESS[arch]), weights=weights)
            model.fit(array_dataset(x[tr], y[tr], args.batch_size, True),
                      epochs=args.epochs, verbose=2)
            probs = model.predict(array_dataset(x[te], y[te], args.batch_size, False),
                                  verbose=0).ravel()
            pred = (probs > 0.5).astype(int)
            oof[arch][rep, te] = pred

            p, r, f, _ = precision_recall_fscore_support(y[te], pred, labels=[0, 1],
                                                         zero_division=0)
            row = {"arch": arch, "split": i, "repeat": rep, "acc": accuracy_score(y[te], pred)}
            for c, cname in enumerate(class_names):
                row[f"{cname}_precision"] = p[c]
                row[f"{cname}_recall"] = r[c]
                row[f"{cname}_f1"] = f[c]
            fold_rows.append(row)
            logger.info("%s | split %d/%d (repeat %d) | acc=%.4f | %.0fs",
                        arch, i + 1, len(splits), rep, row["acc"], time.time() - t0)
    return pd.DataFrame(fold_rows), oof


def bootstrap_classwise(y, pred, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, 2, 3))
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        p, r, f, _ = precision_recall_fscore_support(y[idx], pred[idx], labels=[0, 1],
                                                     zero_division=0)
        out[b] = np.stack([p, r, f], axis=1)
    return out


def compare(oof, y, a, b, rep, n_boot, seed=0):
    ca, cb = oof[a][rep] == y, oof[b][rep] == y
    test = mcnemar_exact(ca, cb)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = ca[idx].mean() - cb[idx].mean()
    lo, hi = percentile_interval(diffs)
    return {"model_A": a, "model_B": b, "repeat": rep,
            "acc_A": round(ca.mean(), 3), "acc_B": round(cb.mean(), 3),
            "A_only_correct": test["A_only_correct"], "B_only_correct": test["B_only_correct"],
            "mcnemar_p": round(test["p"], 4), "delta_acc": round(ca.mean() - cb.mean(), 3),
            "delta_ci_low": round(lo, 3), "delta_ci_high": round(hi, 3)}


def report(args, fold_df, oof, y, class_names):
    out = args.results_dir
    save_table(fold_df, out / "cv_fold_results.csv")

    # (a) mean [95% CI] across all folds x repeats
    metric_cols = [c for c in fold_df.columns if c not in ("arch", "split", "repeat")]
    fold_ci = fold_df.groupby("arch")[metric_cols].agg(lambda v: format_interval(*t_interval(v)))
    logger.info("Fold-level mean [95%% CI]:\n%s", fold_ci.T.to_string())
    save_table(fold_ci.T, out / "fold_level_ci.csv", index=True)

    # (b) class-wise bootstrap CIs on pooled out-of-fold predictions (repeat 0)
    rows = []
    for arch in args.archs:
        pred = oof[arch][0]
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        point = np.stack([p, r, f], axis=1)
        lo, hi = percentile_interval(bootstrap_classwise(y, pred, args.n_boot))
        for c, cname in enumerate(class_names):
            for m, mname in enumerate(["precision", "recall", "f1"]):
                rows.append({"arch": arch, "class": cname, "metric": mname,
                             "value": round(point[c, m], 3),
                             "ci_low": round(lo[c, m], 3), "ci_high": round(hi[c, m], 3)})
    boot_df = pd.DataFrame(rows)
    logger.info("Class-wise bootstrap 95%% CI (out-of-fold, repeat 0):\n%s",
                boot_df.to_string(index=False))
    save_table(boot_df, out / "classwise_bootstrap_ci.csv")

    # (c) pairwise comparisons
    pairs = list(combinations(args.archs, 2))
    if pairs:
        cmp_df = pd.DataFrame([compare(oof, y, a, b, rep, args.n_boot_diff)
                               for a, b in pairs for rep in range(args.n_repeats)])
        logger.info("Architecture comparison:\n%s", cmp_df.to_string(index=False))
        save_table(cmp_df, out / "architecture_comparison.csv")
        if len(pairs) > 1:
            logger.info("%d pairwise comparisons: apply a Holm/Bonferroni correction.", len(pairs))

    # (d) out-of-fold confusion matrices (same repeat as above)
    repeat = 0
    for arch in args.archs:
        y_pred = oof[arch][repeat]
        cm = confusion_matrix(y, y_pred, labels=[0, 1])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        plot_confusion_matrix(cm, class_names, axes[0], "Counts", cbar=False)
        plot_confusion_matrix(cm, class_names, axes[1], "Row-normalized (recall)",
                              normalize=True, cbar=False)
        fig.suptitle(f"{arch}: out-of-fold confusion matrix ({args.n_splits}-fold CV, "
                     f"repeat {repeat}, accuracy = {(y_pred == y).mean():.3f})")
        fig.tight_layout()
        save_figure(fig, out / f"confusion_matrix_{arch.lower()}.png")


def train_final(args, x, y, class_names):
    # Same architecture as in CV but without the Lambda layer, so the saved file
    # loads cleanly (EfficientNet's preprocess_input is a pass-through).
    reset_session(SEED)
    weights = None if args.weights == "none" else args.weights
    model = build_frozen_binary_classifier(FINAL_ARCH, IMG_SIZE, None, weights=weights)
    model.fit(array_dataset(x, y, args.batch_size, True), epochs=args.final_epochs, verbose=2)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / SPEC.model_file
    model.save(model_path)
    (args.models_dir / "stage1_class_names.json").write_text(json.dumps(class_names, indent=2))
    logger.info("Saved %s", model_path)

    reloaded = tf.keras.models.load_model(model_path)
    sample = x[:5].astype("float32")
    match = np.allclose(model.predict(sample, verbose=0), reloaded.predict(sample, verbose=0),
                        atol=1e-5)
    logger.info("Reload sanity check, predictions match: %s", match)


def main():
    args = parse_args()
    setup_logging(args.verbose)
    data_dir = resolve_dataset(args.data, DATA_DIR / "extracted" / "stage1_liquid")
    paths, y, class_names = load_dataset(data_dir)
    x = load_images_to_array(paths, IMG_SIZE)
    logger.info("X: %s %s ~%.0f MB", x.shape, x.dtype, x.nbytes / 1e6)

    if not args.skip_cv:
        fold_df, oof = cross_validate(args, x, y, class_names)
        report(args, fold_df, oof, y, class_names)
    if not args.skip_final:
        train_final(args, x, y, class_names)


if __name__ == "__main__":
    main()
