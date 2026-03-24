# VisionInspect-CNN

A complete and professional image processing project using **PyTorch** and **OpenCV**.

This repository demonstrates an end-to-end workflow:
- synthetic dataset generation
- image preprocessing with OpenCV
- CNN training with PyTorch
- evaluation with confusion matrix and report
- inference on new images
- explainability with activation maps

The included dataset is synthetic so the project runs out of the box and is easy to adapt to a real problem.

## Features

- Synthetic dataset with geometric classes and realistic perturbations
- OpenCV preprocessing: resize, contrast enhancement, edge extraction
- Custom CNN in PyTorch
- Training, evaluation, inference, and explainability scripts
- GitHub-ready structure and outputs

## Structure

```bash
VisionInspect-CNN/
├── configs/default_config.yaml
├── scripts/generate_synthetic_dataset.py
├── src/visioninspect/
│   ├── datasets.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── infer.py
│   └── utils.py
├── results/
├── requirements.txt
└── README.md
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/generate_synthetic_dataset.py
python -m src.visioninspect.train --config configs/default_config.yaml
python -m src.visioninspect.evaluate --config configs/default_config.yaml
python -m src.visioninspect.infer --image data/processed/test/star/star_0000.png --checkpoint results/best_model.pt
```

## Example demo results

The repository includes result placeholders and scripts to regenerate:
- `results/demo_metrics.json`
- `results/demo_notes.md`

Once trained locally, the scripts also generate:
- `training_curves.png`
- `confusion_matrix.png`
- `sample_predictions.png`
- `activation_maps.png`

## Why this is a good GitHub project

This project shows that I can:
- structure a computer vision project cleanly
- combine traditional image processing and deep learning
- use PyTorch professionally for training and evaluation
- use OpenCV for practical preprocessing
- generate readable outputs and reproducible experiments
