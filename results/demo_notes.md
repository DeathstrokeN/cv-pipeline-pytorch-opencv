# Demo notes

This repository is shipped with the full pipeline and a synthetic dataset generator.

To produce your own real results for GitHub screenshots, run:

```bash
python scripts/generate_synthetic_dataset.py
python -m src.visioninspect.train --config configs/default_config.yaml
```

The training script will then create:
- training curves
- confusion matrix
- prediction samples
- activation maps
- metrics JSON
- classification report
