# Greeno: Hierarchical Waste Classification

Code accompanying the Greeno paper: a four-stage, hierarchical deep-learning
pipeline that sorts waste images by **liquid content**, **component count**,
**recyclability** and **material type**. The repository also contains the
**data-leakage (near-duplicate) analysis** used to clean the datasets, and the
**end-to-end external validation** of the full cascade on real-world images.

## Pipeline

```mermaid
flowchart LR
    img([Waste image]) --> s1{Stage 1<br/>Liquid?<br/><i>EfficientNetB0</i>}
    s1 -- liquid --> liquid[liquid]
    s1 -- non liquid --> s2{Stage 2<br/>Multi-component?<br/><i>EfficientNetB0</i>}
    s2 -- multi --> multi[multi]
    s2 -- single --> s3{Stage 3<br/>Recyclable?<br/><i>DenseNet121</i>}
    s3 -- non recyclable --> nonrec[non recyclable]
    s3 -- recyclable --> s4{Stage 4<br/>Material<br/><i>Xception</i>}
    s4 --> organic[organic]
    s4 --> paper[paper]
    s4 --> plastic[plastic]
    s4 --> other[other]
```

| Stage | Task | Model | Evaluation |
| :-: | :--- | :--- | :--- |
| 1 | liquid vs. non-liquid | EfficientNetB0 (frozen) | 2 x 5-fold repeated stratified CV vs. MobileNetV2 |
| 2 | multi- vs. single-component | EfficientNetB0 (frozen) | 3 x 5-fold repeated stratified CV vs. MobileNetV2, ResNet50V2 |
| 3 | recyclable vs. non-recyclable | DenseNet121 (frozen, then fine-tuned) | stratified 70 / 15 / 15 split |
| 4 | organic / other / paper / plastic | Xception (fine-tuned) | held-out Kaggle test split |
| All | end-to-end cascade | all four | external real-world validation set |

## Repository structure

```text
.
├── src/greeno/                    # reusable library code
│   ├── config.py                     # paths, seeds, stage specifications
│   ├── io_utils.py                   # archive extraction, image discovery
│   ├── keras_utils.py                # tf.data pipelines, model builders
│   ├── metrics.py                    # class-wise metrics, CIs, McNemar
│   ├── duplicates.py                 # pHash + ResNet50 near-duplicate search
│   ├── plotting.py                   # confusion matrices, figure saving
│   └── cli.py                        # shared CLI / logging helpers
├── scripts/                          # one entry point per experiment
│   ├── download_datasets.py
│   ├── detect_near_duplicates.py
│   ├── build_clean_datasets.py
│   ├── train_stage1_liquid.py
│   ├── train_stage2_multicomponent.py
│   ├── train_stage3_recyclability.py
│   ├── train_stage4_material.py
│   └── evaluate_external_validation.py
├── tests/                            # unit tests (no GPU / datasets needed)
├── data/      README.md              # expected dataset layout and sources
├── models/    README.md              # trained model files and their contracts
├── results/   README.md              # generated tables and figures
├── AGENTS.md                         # orientation for AI coding agents
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.10 or newer is required. A GPU is strongly recommended for training.

```bash
git clone https://github.com/omar-moustafa-code/waste_sorting_cascade.git
cd waste_sorting_cascade

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"                             # or: pip install -r requirements.txt && pip install -e .
```

Optional extras can be installed separately: `data` (Hugging Face Hub,
kagglehub), `train` (TensorFlow), `dedup` (PyTorch, torchvision, imagehash),
`avif` (AVIF image support) and `dev` (pytest, ruff).

**Google Colab / Kaggle:** clone the repository, run `pip install -e ".[all]"`
and `python scripts/download_datasets.py`; everything else works unchanged.

## Data

| Stage | Dataset | Source |
| :-: | :--- | :--- |
| 1, 2 | Liquid and multi-component images (this project) | [Hugging Face: omarmoustafa/waste_sorting_cascade_datasets](https://huggingface.co/datasets/omarmoustafa/waste_sorting_cascade_datasets) |
| 3 | Recyclables vs. non-recyclables | [GitHub: chrisfejiro/BinaryClassification-Recyclables-and-non-Recyclables-](https://github.com/chrisfejiro/BinaryClassification-Recyclables-and-non-Recyclables-) (pinned commit) |
| 4 | Custom Waste Classification (9 classes) | [Kaggle: wasifmahmood01/custom-waste-classification-dataset](https://www.kaggle.com/datasets/wasifmahmood01/custom-waste-classification-dataset) |
| all | External validation images | industry partner, not public |

Download all public datasets into `data/raw/` with one command (Kaggle may ask
for [API credentials](https://www.kaggle.com/docs/api#authentication)):

```bash
python scripts/download_datasets.py
```

See [`data/README.md`](data/README.md) for licenses, the folder layout and the
ground-truth Excel format. Default locations can be overridden with environment
variables:

| Variable | Default | Contents |
| :--- | :--- | :--- |
| `GREENO_DATA_DIR` | `./data` | raw and cleaned datasets |
| `GREENO_MODELS_DIR` | `./models` | trained `.keras` models |
| `GREENO_RESULTS_DIR` | `./results` | tables and figures |

## Reproducing the paper

Run the steps in order. Every script has `--help` with its options and defaults.

### 0. Download the data

```bash
python scripts/download_datasets.py
```

### 1. Data-leakage analysis and de-duplication (stages 3, 4 and external validation)

```bash
# Pass 1: find candidate near-duplicate pairs and render review sheets
python scripts/detect_near_duplicates.py kaggle-waste
python scripts/detect_near_duplicates.py recyclable-labeled
python scripts/detect_near_duplicates.py true-labels

# Review results/duplicates/<dataset>/candidate_pairs.csv using the JPEG sheets
# in review_sheets/: set the "decision" column to d (duplicate) or n (not).

# Pass 2: the same commands summarise the review and write duplicate groups
python scripts/detect_near_duplicates.py kaggle-waste
python scripts/detect_near_duplicates.py recyclable-labeled
python scripts/detect_near_duplicates.py true-labels

# Build de-duplicated datasets (duplicates are removed from the evaluation side)
python scripts/build_clean_datasets.py
```

### 2. Train the four stages

```bash
python scripts/train_stage1_liquid.py
python scripts/train_stage2_multicomponent.py
python scripts/train_stage3_recyclability.py   # uses data/clean_datasets/recyclable_labeled.zip
python scripts/train_stage4_material.py --base-model models/xception_finetuned.keras
```

Stage 1 and 2 scripts run the cross-validated architecture comparison and then
train the final model on all data. Use `--skip-cv` to only train the final
model, or `--skip-final` to only run the comparison. Stage 2 checkpoints after
every fold and resumes automatically if interrupted.

### 3. External validation of the full cascade

```bash
python scripts/evaluate_external_validation.py \
    --images data/raw/external_val.zip data/raw/labeled_output.zip \
    --labels-xlsx data/raw/true_labels.xlsx
```

## Statistical methodology

* **Cross-validation intervals:** stage 1 reports Student-t intervals over
  folds; stage 2 uses the Nadeau & Bengio (2003) corrected resampled
  t-interval, which accounts for overlapping training sets across folds.
* **Class-wise intervals:** percentile bootstrap (2,000 resamples) on pooled
  out-of-fold predictions.
* **Model comparison:** exact McNemar tests on out-of-fold predictions and
  paired bootstrap tests on metric differences, with Holm correction for
  multiple comparisons.
* **External validation:** per-stage accuracy and macro precision / recall / F1
  on the images that actually reach each stage, end-to-end accuracy, per-class
  bootstrap CIs and a first-failing-stage error analysis.
* **Reproducibility:** fixed seeds (`42`) for data splits, bootstrap resampling
  and model initialisation. GPU non-determinism can still cause small
  run-to-run differences.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## Citation

If you use this code, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
