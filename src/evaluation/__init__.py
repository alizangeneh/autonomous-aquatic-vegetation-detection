"""
Evaluation subpackage.

Contains:
- metric implementations (IoU, F1, Precision, Recall)
- robustness tests (stress tests via controlled perturbations)

Design goals:
- lightweight
- reproducible
- safe to run even before full model/pipeline is implemented
"""
