Autonomous Aquatic Vegetation Detection Using Multimodal Sensing

This repository implements an end-to-end, engineering-oriented pipeline for autonomous detection of aquatic vegetation under real-world sensing conditions.
The project emphasizes robustness, reproducibility, and system-level design rather than isolated algorithmic performance.

The work is structured to reflect the expectations of an Engineering Doctorate (EngD) or applied doctoral research environment, where sensing, data processing, machine learning, and validation must function together as a coherent system.

Project Motivation

Monitoring aquatic vegetation is an important task in environmental management, waterway maintenance, and ecological assessment. In real operational settings, this task is complicated by multiple sensing-related challenges, including optical attenuation in water, turbidity caused by suspended particles, surface effects such as sun glint and wave-induced blur, and highly variable, noisy data.

This project explicitly addresses these issues by modeling sensing imperfections and evaluating machine learning models under controlled degradations, instead of assuming ideal or laboratory-clean inputs.

Scope and Design Philosophy

This repository is not intended to be a benchmark competition entry or a polished commercial product.
It is designed around the following principles:

Engineering realism rather than idealized assumptions

Full reproducibility through script-based pipelines

Clear modular separation between sensing, modeling, training, and evaluation

Extensibility toward real sensors, UAV data, or field deployment

The system remains useful and meaningful even before real hardware or field data are introduced.

High-Level Pipeline Overview

Raw Data Ingestion
Raw images or sensor-derived data are placed under the data/raw directory.

Dataset Construction
Raw data are organized into a standardized train, validation, and test layout using scripted dataset builders.

Preprocessing
Images and masks are resized, normalized, and converted into tensor-ready formats to ensure consistent downstream processing.

Sensing and Noise Modeling
Aquatic sensing effects such as optical attenuation, turbidity, wave blur, and sun glint are simulated in a controlled and reproducible manner.

Model Training
Lightweight segmentation models are trained using a configurable training pipeline designed for stability and clarity.

Evaluation and Robustness Testing
Model performance is evaluated using standard metrics and stress-tested under increasing levels of simulated environmental degradation.

Repository Structure (Conceptual)

data: raw and processed datasets (not version-controlled)

docs: system-level documentation and design notes

notebooks: optional exploratory analysis

reports: logs, checkpoints, figures, and evaluation outputs

scripts: convenience scripts for training and evaluation

src: core implementation (configuration, data, sensors, models, training, evaluation, utilities)

tests: minimal smoke tests to verify structural integrity

Configuration

All major parameters are centralized in a single configuration file located under src/config/default.yaml.
This includes dataset paths, sensing parameters, model selection, training hyperparameters, and evaluation settings.

The pipeline is designed to run safely even if YAML support is unavailable, falling back to conservative defaults.

Models

The repository currently includes compact, self-contained implementations of:

A UNet-style encoder–decoder network

A lightweight DeepLab-style architecture with atrous spatial pyramid pooling

Models are intentionally kept simple to emphasize integration, robustness, and system behavior rather than architectural novelty.

Evaluation Strategy

Evaluation is performed at two levels.

First, standard segmentation metrics are computed, including Intersection over Union, F1-score, precision, and recall.

Second, robustness analysis is conducted by systematically degrading predictions or inputs to simulate real-world aquatic sensing challenges such as increased turbidity, surface reflections, wave blur, and attenuation.

Results are exported in structured, machine-readable formats suitable for reporting and analysis.

Intended Audience

This project is suitable for:

Engineering Doctorate (EngD) or applied PhD applicants

Researchers working on autonomous systems and environmental sensing

Robotics and embedded systems practitioners transitioning into applied AI

Committees interested in system-level engineering competence rather than isolated models

What This Project Is Not

This project is not a wet-lab or biology-focused study.
It is not a purely theoretical machine learning contribution.
It is not a production-ready monitoring system.
It is not a dataset release.

Reproducibility and Engineering Practice

All experiments are script-driven.
Random seeds are centrally controlled.
Data is explicitly separated by processing stage.
No critical logic is hidden inside notebooks.

License

This repository is provided for academic and research demonstration purposes.
Refer to the LICENSE file for details.

Author Note

This project reflects a deliberate focus on engineering maturity, practical system design, and readiness for applied doctoral-level research in autonomous, sensing-driven systems.

Author and Project Ownership

This project was designed and implemented by:

Ali Zangeneh
MSc and BSc in Computer Engineering

Background and Expertise:

Computer Engineering with a strong focus on software systems and artificial intelligence

Hands-on experience in robotics projects, including autonomous navigation and firefighting robots

Practical work with embedded systems and sensors using AVR microcontrollers

Experience in building end-to-end pipelines from sensor data acquisition to algorithmic decision-making

Strong background in programming, machine learning, and applied AI

Teaching and technical mentoring experience in academic and vocational environments

This repository reflects an individual engineering effort aimed at demonstrating system-level thinking, practical implementation skills, and readiness for applied doctoral-level research in autonomous and sensing-driven systems.