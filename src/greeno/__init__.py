"""Greeno: a four-stage hierarchical waste-classification pipeline.

Stage 1  liquid vs. non-liquid               (EfficientNetB0)
Stage 2  multi-component vs. single          (EfficientNetB0)
Stage 3  recyclable vs. non-recyclable       (DenseNet121)
Stage 4  material: organic/other/paper/plastic (Xception)
"""

__version__ = "1.0.0"
