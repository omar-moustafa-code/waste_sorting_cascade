# AGENTS.md

Orientation for AI coding agents (and new contributors) working in this repository.

## What this is

Research code for the waste sorting cascade (Greeno): four binary/multi-class
image classifiers chained into one pipeline (liquid → multi-component →
recyclability → material), plus a near-duplicate data-leakage analysis and an
end-to-end external validation. Python ≥ 3.10, TensorFlow/Keras for models,
PyTorch only for the duplicate search.

## Layout

* `src/greeno/` — importable library (install with `pip install -e .`).
  `config.py` is the single source of truth for paths, seeds and per-stage
  model specs (`STAGES`: file name, class order, preprocessing).
* `scripts/` — one CLI entry point per experiment; each has `--help`. Run them
  from the repository root, in the order given in `README.md`.
* `tests/` — fast unit tests; they need no GPU and no datasets. Tests that
  need TensorFlow skip themselves when it is not installed (as in CI).
* `data/`, `models/`, `results/` — git-ignored working folders (only their
  `README.md` files are tracked).

## Commands

```bash
pip install -e ".[dev]"            # lightweight: lint + tests
pip install -e ".[all]"            # everything needed to reproduce the paper
ruff check .                       # lint (must pass)
pytest                             # unit tests (must pass)
python scripts/download_datasets.py
```

## Conventions

* snake_case for every file, folder, function, variable and CLI flag
  (`--kebab-case` on the command line maps to `snake_case` in code).
* No hard-coded absolute paths: use `greeno.config` constants or CLI flags;
  environment overrides are `GREENO_DATA_DIR`, `GREENO_MODELS_DIR`,
  `GREENO_RESULTS_DIR`.
* Scripts log with `logging` (never bare `print`) and write every table and
  figure to disk; they never call `plt.show()`.
* Keep TensorFlow and PyTorch imports out of modules that tests import
  (`metrics.py`, `duplicates.py` top level, `io_utils.py`, `config.py`).
* Decode images with `greeno.keras_utils.read_rgb` / `path_dataset`, not
  `tf.io.decode_image` directly: TensorFlow decodes JPEGs (bit-identical to the
  original experiments) and Pillow decodes everything else, because TensorFlow's
  decoder rejects transparent WebP and can crash on PNG/WebP next to Pillow.
* Class order is alphabetical by folder name and must match `STAGES` in
  `config.py`; changing a label name changes the model contract.
* Line length 100; `ruff` config lives in `pyproject.toml`.

## Guardrails

* Do not change default hyper-parameters, seeds, fold counts or statistical
  procedures without being asked: they reproduce the published results.
* Never commit datasets, model files (`*.keras`, `*.h5`), result files or
  secrets. The external-validation data is private and must stay out of the repo.
* Stage 4 fine-tunes a separately trained 9-class Xception
  (`models/xception_finetuned.keras`); it is not produced by these scripts.
