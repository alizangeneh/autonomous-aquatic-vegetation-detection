"""
Autonomous Aquatic Vegetation Detection Using Multimodal Sensing

This package contains the core implementation of the project, including:
- Sensor and noise modeling
- Data preprocessing and dataset generation
- Machine learning models and training pipelines
- Evaluation and robustness testing

All executable logic is organized in submodules.
Configuration is handled centrally via src/config.
"""

__version__ = "0.1.0"

__all__ = [
    "config",
    "data",
    "sensors",
    "models",
    "training",
    "evaluation",
    "utils",
]
