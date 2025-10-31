E-PANNs — Siren classification (ambulance, firetruck, police, traffic)

This repository contains a starter implementation to train a simplified E-PANNs-like model on a local dataset arranged as `DATASET/<class>/*.wav`.

Files added:
- `requirements.txt` — Python packages required.
- `src/data.py` — Dataset and preprocessing (log-mel spectrograms).
- `src/model.py` — Simplified E-PANNs model (timm backbone + attention pooling).
- `src/train.py` — Minimal training loop and evaluation.

Quick start (recommended in a venv):

1) Install dependencies

```bash
python -m pip install -r requirements.txt
```

2) Run a short training smoke test (CPU):

```bash
python -m src.train --dataset DATASET --epochs 1 --batch-size 4 --cpu
```

Notes:
- The code uses `timm` for the backbone (EfficientNet). If you prefer a pure PyTorch backbone, I can add one.
- Default audio sample rate detected in the dataset is 44100 Hz and default duration is 5s (configurable in `SirenDataset`).

Next steps I can take for you:
- Add a notebook-ready cell set (in `e-panns.ipynb`) that wires these modules and demonstrates a single-epoch run.
- Add SpecAugment and stronger augmentation.
- Add metrics (F1 per class, confusion matrix) and visualization cells.
- Convert training to use PyTorch Lightning if you want a cleaner training loop.

Tell me which next step you want me to do now (I can update the notebook and run a smoke test).