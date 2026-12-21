# Models

Trained models are written here by the training scripts and read by
`scripts/evaluate_external_validation.py`. Model files are not version-controlled.

| File | Written by | Architecture | Classes (index order) | Input preprocessing |
| :--- | :--- | :--- | :--- | :--- |
| `stage1_liquid_efficientnetb0.keras` | `train_stage1_liquid.py` | EfficientNetB0 | `liquid`, `non liquid` | raw 0-255 |
| `stage2_multicomponent_efficientnetb0.keras` | `train_stage2_multicomponent.py` | EfficientNetB0 | `multi`, `single` | raw 0-255 |
| `stage3_recyclability_densenet121.keras` | `train_stage3_recyclability.py` | DenseNet121 | `non recyclable`, `recyclable` | ImageNet mean/std |
| `stage4_material_xception.keras` | `train_stage4_material.py` | Xception | `organic`, `other`, `paper`, `plastic` | `x / 127.5 - 1` |

Stage 4 also needs `xception_finetuned.keras`, the 9-class Xception fine-tuned
on the Kaggle dataset in the first project phase (pass a different path with
`--base-model`).
