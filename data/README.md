# Data

Datasets are **not** stored in this repository. Download the public ones with:

```bash
pip install -e ".[data]"
python scripts/download_datasets.py            # or: --only hf github kaggle
```

Every `--data` argument also accepts any other folder or a `.zip` archive
(archives are extracted once into `data/extracted/`). The base folder can be
moved with `GREENO_DATA_DIR`.

## Sources

| Stage | Dataset | Folder (after download) | Source | License |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Liquid vs. non-liquid (1,056 images) | `raw/waste_sorting_cascade_datasets/stage1_liquid/` | [Hugging Face: omarmoustafa/waste_sorting_cascade_datasets](https://huggingface.co/datasets/omarmoustafa/waste_sorting_cascade_datasets) (`stage1_liquid`) | annotations CC BY-NC 4.0; images third-party, non-commercial research use |
| 2 | Multi- vs. single-component (1,746 images) | `raw/waste_sorting_cascade_datasets/stage2_multicomponent/` | same, config `stage2_multicomponent` | same |
| 3 | Recyclables vs. non-recyclables (34,459 images) | `raw/recyclable_labeled/` | [GitHub: chrisfejiro/BinaryClassification-Recyclables-and-non-Recyclables-](https://github.com/chrisfejiro/BinaryClassification-Recyclables-and-non-Recyclables-), folder `DatasetFinal/`, commit `3b00922` | none stated by the owner; not redistributed |
| 4 | Custom Waste Classification (9 classes) | `raw/kaggle_waste/` | [Kaggle: wasifmahmood01/custom-waste-classification-dataset](https://www.kaggle.com/datasets/wasifmahmood01/custom-waste-classification-dataset) | see the Kaggle page; not redistributed |
| all | External validation (real-world images) | `raw/external_val.zip`, `raw/labeled_output.zip`, `raw/true_labels.xlsx` | industry partner, **not public** | n/a |

The Hugging Face dataset card documents how stages 1-2 were collected and
cleaned (duplicate removal, label-conflict resolution, format conversion,
metadata/GPS stripping) and lists every removed file.

## Layout

```text
data/
├── raw/
│   ├── waste_sorting_cascade_datasets/       # Hugging Face dataset (stages 1-2)
│   │   ├── stage1_liquid/train/{liquid,non_liquid}/
│   │   └── stage2_multicomponent/{train,test}/{multi_component,single_component}/
│   ├── recyclable_labeled/{Recyclables,Non-Recyclables}/   # stage 3
│   ├── kaggle_waste/.../{train,test}/<9 classes>/          # stage 4
│   ├── external_val.zip                      # private
│   ├── labeled_output.zip                    # private
│   └── true_labels.xlsx                      # private
├── clean_datasets/       # written by scripts/build_clean_datasets.py
├── extracted/            # automatic archive extraction cache
└── splits/               # materialised train/val/test splits
```

## Ground-truth Excel format (external validation)

`true_labels.xlsx` must have six columns, in this order (header names are ignored):

| # | Content | Values |
| :-: | :--- | :--- |
| 1 | image file name | e.g. `IMG_0001.jpg` |
| 2 | liquid | `liquid`, `non liquid` |
| 3 | component | `multi`, `single` |
| 4 | recyclability | `recyclable`, `non recyclable` |
| 5 | material | `organic`, `other`, `paper`, `plastic` |
| 6 | final category | one of the seven cascade outputs |
