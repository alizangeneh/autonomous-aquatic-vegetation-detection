# Data Directory

This directory contains all data used in the project, organized by processing stage.

## Structure

- raw/
  Original, unmodified datasets obtained from external sources or sensors.
- interim/
  Intermediate data generated during preprocessing.
- processed/
  Final datasets used for training and evaluation.
- simulated_water_noise/
  Synthetic datasets augmented with aquatic optical noise
  (e.g., turbidity, sun glint, wave-induced blur).

## Notes

- Raw data may be excluded from version control due to size or licensing.
- All data transformations should be reproducible via scripts in `src/data`.
