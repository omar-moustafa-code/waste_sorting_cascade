"""Stage 2: multi-component vs. single-component.

1. ``n_repeats`` x ``n_splits`` stratified CV of MobileNetV2, EfficientNetB0 and
   ResNet50V2 (frozen backbones). Progress is checkpointed after every fold, so
   an interrupted run resumes where it stopped.
2. Fold-level corrected resampled t-intervals (Nadeau & Bengio, 2003).
3. Paired bootstrap CIs on pooled out-of-fold predictions, paired bootstrap
   tests on metric differences (Holm-adjusted) and exact McNemar tests.
4. Class-wise metric plot and out-of-fold confusion matrices.
5. Final EfficientNetB0 trained on all images and saved as
   ``stage2_multicomponent_efficientnetb0.keras``.

Expected data layout (``train/``/``test/`` levels are optional and ignored; this
is the layout of the published ``stage2_multicomponent`` dataset)::

    <data>/[split/]multi_component/*.jpg
    <data>/[split/]single_component/*.jpg
"""

from __future__ import annotations

import itertools
import logging
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
from tensorflow.keras import layers

from greeno.cli import base_parser, save_table, setup_logging
from greeno.config import DATA_DIR, HF_DATASETS_DIR, SEED, STAGES
from greeno.io_utils import collect_labelled_images, resolve_dataset
from greeno.keras_utils import build_frozen_binary_classifier, path_dataset, reset_session
from greeno.metrics import (
    classwise_metrics,
    corrected_resampled_t_interval,
    format_interval,
    mcnemar_exact,
    percentile_interval,
    two_sided_bootstrap_p,
)
from greeno.plotting import plot_confusion_matrix, save_figure

logger = logging.getLogger("greeno.stage2")

IMG_SIZE = (224, 224)
FINAL_ARCH = "EfficientNetB0"
SPEC = STAGES[2]


def scaling_layer(arch: str) -> layers.Layer:
    """Input scaling inside the model (EfficientNet expects raw 0-255 pixels)."""
    if arch == "EfficientNetB0":
        return layers.Rescaling(1.0)
    return layers.Rescaling(1 / 127.5, offset=-1)  # MobileNetV2, ResNet50V2


def parse_args():
    p = base_parser(__doc__.split("\n")[0], "stage2_multicomponent")
    p.add_argument("--data", type=Path, default=HF_DATASETS_DIR / "stage2_multicomponent",
                   help="Class-folder dataset (directory or .zip).")
    p.add_argument("--archs", nargs="+", default=["MobileNetV2", "EfficientNetB0", "ResNet50V2"])
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--final-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    p.add_argument("--skip-cv", action="store_true", help="Only train the final model.")
    p.add_argument("--skip-final", action="store_true", help="Only run cross-validation.")
    return p.parse_args()


def load_dataset(root: Path):
    files = collect_labelled_images(root)
    if not files:
        raise SystemExit(f"No images found under {root}")
    class_names = sorted({c for _, c in files})
    if len(class_names) != 2:
        raise SystemExit(f"Expected 2 classes for the binary model, found {class_names}")
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    paths = np.array([str(p) for p, _ in files])
    labels = np.array([class_to_idx[c] for _, c in files], dtype=np.int32)
    logger.info("Classes: %s | images: %d\n%s", class_names, len(paths),
                pd.Series(labels).map(dict(enumerate(class_names))).value_counts())
    return paths, labels, class_names


def cross_validate(args, paths, labels, class_names, weights):
    ckpt = args.results_dir / "cv_checkpoint.pkl"
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            state = pickle.load(f)
        logger.info("Resuming from checkpoint: %d folds done", len(state["fold_rows"]))
    else:
        state = {"oof_probs": {a: np.full((args.n_repeats, len(paths)), np.nan, np.float32)
                               for a in args.archs},
                 "fold_rows": []}
    done = {(r["arch"], r["repeat"], r["fold"]) for r in state["fold_rows"]}
    t0 = time.time()

    for rep in range(args.n_repeats):
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=SEED + rep)
        for fold, (tr, te) in enumerate(skf.split(paths, labels)):
            for arch in args.archs:
                if (arch, rep, fold) in done:
                    continue
                seed = SEED + 1000 * rep + 10 * fold
                reset_session(seed)
                model = build_frozen_binary_classifier(arch, IMG_SIZE, scaling_layer(arch),
                                                       weights=weights)
                train_ds = path_dataset(paths[tr], labels[tr], IMG_SIZE, args.batch_size,
                                        training=True, seed=seed)
                test_ds = path_dataset(paths[te], labels[te], IMG_SIZE, args.batch_size,
                                       training=False)
                # The held-out fold is NOT used for validation / model selection.
                model.fit(train_ds, epochs=args.epochs, verbose=0)
                probs = model.predict(test_ds, verbose=0).ravel()
                pred = (probs > 0.5).astype(int)

                state["oof_probs"][arch][rep, te] = probs
                row = {"arch": arch, "repeat": rep, "fold": fold, "n_train": len(tr),
                       "n_test": len(te), "auc": roc_auc_score(labels[te], probs)}
                row.update(classwise_metrics(labels[te], pred, class_names))
                state["fold_rows"].append(row)

                ckpt.parent.mkdir(parents=True, exist_ok=True)
                with open(ckpt, "wb") as f:
                    pickle.dump(state, f)
                logger.info("[%5.1f min] rep %d fold %d %-15s acc=%.3f macroF1=%.3f auc=%.3f",
                            (time.time() - t0) / 60, rep, fold, arch, row["accuracy"],
                            row["macro_f1"], row["auc"])
    return state


def report(args, state, labels, class_names):
    out, archs, y = args.results_dir, args.archs, labels
    n = len(y)
    folds_df = pd.DataFrame(state["fold_rows"])

    # ---- Fold-level corrected resampled t-intervals ----
    metric_cols = [c for c in folds_df.columns
                   if c not in ("arch", "repeat", "fold", "n_train", "n_test")]
    rows = []
    for arch, g in folds_df.groupby("arch"):
        ntr, nte = g["n_train"].mean(), g["n_test"].mean()
        for m in metric_cols:
            mean, lo, hi = corrected_resampled_t_interval(g[m].values, ntr, nte)
            rows.append({"arch": arch, "metric": m, "mean": mean, "ci_low": lo, "ci_high": hi,
                         "fold_std": g[m].std(ddof=1)})
    fold_ci = pd.DataFrame(rows)
    fold_ci["ci_95"] = [format_interval(r.mean, r.ci_low, r.ci_high) for r in fold_ci.itertuples()]
    logger.info("Fold-level 95%% CIs (%dx%d-fold, corrected resampled t):\n%s", args.n_repeats,
                args.n_splits, fold_ci.pivot(index="metric", columns="arch", values="ci_95"))
    save_table(folds_df, out / "cv_fold_results.csv")
    save_table(fold_ci, out / "fold_level_ci.csv")

    # ---- Paired bootstrap on pooled out-of-fold predictions ----
    for a in archs:
        if np.isnan(state["oof_probs"][a]).any():
            raise RuntimeError(f"Missing out-of-fold predictions for {a}")
    preds = {a: (state["oof_probs"][a] > 0.5).astype(int) for a in archs}  # (repeats, N)
    metric_names = list(classwise_metrics(y, preds[archs[0]][0], class_names))

    def avg_metrics(idx, arch):
        """Metrics on one bootstrap sample, averaged over repeats."""
        vals = [list(classwise_metrics(y[idx], preds[arch][r][idx], class_names).values())
                for r in range(args.n_repeats)]
        return np.mean(vals, axis=0)

    rng = np.random.default_rng(SEED)
    boot = {a: np.zeros((args.n_boot, len(metric_names))) for a in archs}
    for b in range(args.n_boot):
        idx = rng.integers(0, n, n)  # SAME resample for all archs -> paired
        for a in archs:
            boot[a][b] = avg_metrics(idx, a)
    point = {a: avg_metrics(np.arange(n), a) for a in archs}

    rows = []
    for a in archs:
        for j, m in enumerate(metric_names):
            lo, hi = percentile_interval(boot[a][:, j])
            rows.append({"arch": a, "metric": m, "estimate": point[a][j],
                         "ci_low": lo, "ci_high": hi})
    boot_ci = pd.DataFrame(rows)
    boot_ci["ci_95"] = [format_interval(r.estimate, r.ci_low, r.ci_high)
                        for r in boot_ci.itertuples()]
    logger.info("Bootstrap 95%% CIs on pooled out-of-fold predictions:\n%s",
                boot_ci.pivot(index="metric", columns="arch", values="ci_95"))
    save_table(boot_ci, out / "bootstrap_ci.csv")

    # ---- (a) Paired bootstrap on metric differences ----
    pairs = list(itertools.combinations(archs, 2))
    rows = []
    for a, b in pairs:
        for j, m in enumerate(metric_names):
            diff = boot[a][:, j] - boot[b][:, j]
            lo, hi = percentile_interval(diff)
            rows.append({"A": a, "B": b, "metric": m, "diff_a_minus_b": point[a][j] - point[b][j],
                         "ci_low": lo, "ci_high": hi, "p_boot": two_sided_bootstrap_p(diff),
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    diff_df = pd.DataFrame(rows)
    if not diff_df.empty:
        diff_df["p_holm"] = np.nan
        for m in metric_names:
            mask = diff_df["metric"] == m
            diff_df.loc[mask, "p_holm"] = multipletests(diff_df.loc[mask, "p_boot"],
                                                        method="holm")[1]
        logger.info("Paired bootstrap: accuracy and macro-F1 differences:\n%s",
                    diff_df[diff_df.metric.isin(["accuracy", "macro_f1"])].round(4))
        save_table(diff_df, out / "paired_bootstrap_differences.csv")

    # ---- (b) Exact McNemar test per repeat ----
    rows = [{"A": a, "B": b, "repeat": r,
             **mcnemar_exact(preds[a][r] == y, preds[b][r] == y)}
            for a, b in pairs for r in range(args.n_repeats)]
    if rows:
        mc = pd.DataFrame(rows)
        summary = (mc.groupby(["A", "B"])
                   .agg(A_only_correct=("A_only_correct", "mean"),
                        B_only_correct=("B_only_correct", "mean"),
                        p_median=("p", "median"), p_max=("p", "max"))
                   .reset_index())
        summary["p_holm_median_p"] = multipletests(summary["p_median"], method="holm")[1]
        logger.info("McNemar's exact test:\n%s\n%s", mc.round(4), summary.round(4))
        save_table(mc, out / "mcnemar_per_repeat.csv")
        save_table(summary, out / "mcnemar_summary.csv")

    # ---- Class-wise metric plot ----
    plot_metrics = [f"{c}_{m}" for c in class_names for m in ("precision", "recall", "f1")]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(plot_metrics) * len(archs))))
    ypos, yticks, ylabels = 0, [], []
    colors = plt.cm.tab10.colors
    for m in plot_metrics:
        start = ypos
        for i, a in enumerate(archs):
            r = boot_ci[(boot_ci.arch == a) & (boot_ci.metric == m)].iloc[0]
            ax.errorbar(r.estimate, ypos, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                        fmt="o", color=colors[i], capsize=3,
                        label=a if m == plot_metrics[0] else None)
            ypos += 1
        yticks.append((start + ypos - 1) / 2)
        ylabels.append(m)
        ypos += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.invert_yaxis()
    ax.set_xlabel("Score (95% bootstrap CI)")
    ax.set_title(f"Class-wise metrics, {args.n_repeats}x{args.n_splits} stratified CV "
                 "(out-of-fold)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save_figure(fig, out / "classwise_metrics.png")

    # ---- Confusion matrices (probabilities averaged over repeats) ----
    fig, axes = plt.subplots(1, len(archs), figsize=(6 * len(archs), 5), squeeze=False)
    for ax, arch in zip(axes[0], sorted(archs)):
        y_pred = (state["oof_probs"][arch].mean(axis=0) > 0.5).astype(int)
        plot_confusion_matrix(confusion_matrix(y, y_pred), class_names, ax, arch)
    fig.suptitle("Confusion Matrices - Model Comparison", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out / "confusion_matrices.png")


def train_final(args, paths, labels, weights):
    reset_session(SEED)
    model = build_frozen_binary_classifier(FINAL_ARCH, IMG_SIZE, scaling_layer(FINAL_ARCH),
                                           weights=weights)
    ds = path_dataset(paths, labels, IMG_SIZE, args.batch_size, training=True, seed=SEED)
    model.fit(ds, epochs=args.final_epochs, verbose=1)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / SPEC.model_file
    model.save(model_path)
    logger.info("Final %s trained on %d images for %d epochs -> %s",
                FINAL_ARCH, len(paths), args.final_epochs, model_path)


def main():
    args = parse_args()
    setup_logging(args.verbose)
    weights = None if args.weights == "none" else args.weights
    root = resolve_dataset(args.data, DATA_DIR / "extracted" / "stage2_multicomponent")
    paths, labels, class_names = load_dataset(root)

    if not args.skip_cv:
        state = cross_validate(args, paths, labels, class_names, weights)
        report(args, state, labels, class_names)
    if not args.skip_final:
        train_final(args, paths, labels, weights)


if __name__ == "__main__":
    main()
