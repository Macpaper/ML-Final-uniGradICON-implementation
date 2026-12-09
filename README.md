# ML Final Project — uniGradICON Implementation

A 2D implementation of the uniGradICON medical image
registration approach for our Machine Learning Image Analysis
final project at UVA.

## Project Overview

Our project consists of two experiments:

1. **Brain MRI Registration:** Train and evaluate a registration
   model on 2D brain MRI images.
2. **Cross-Domain Generalization:** Train a registration model on
   MNIST digits and evaluate it on both unseen MNIST images
   and Google Draw images without fine-tuning.

Both models use a four-stage registration network with local
normalized cross-correlation (LNCC) and gradient inverse
consistency regularization.

## Installation

Clone the repository:

```bash
git clone https://github.com/Macpaper/ML-Final-uniGradICON-implementation.git
cd ML-Final-uniGradICON-implementation
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux/Rivanna:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

An NVIDIA GPU with CUDA-enabled PyTorch is recommended.
The current implementation was trained and tested on Rivanna.

## Datasets and Trained Models

Datasets and model checkpoints are not included in this
repository due to their file sizes. Obtain these separately
from the team.

The current scripts expect the following directory structure:

```text
Parent Directory/
├── uniGradICON/
│   └── datasets/
│       ├── brain/
│       ├── mnist/
│       └── google_draw/
└── ML-Final-uniGradICON-implementation/
    ├── model.py
    ├── train_brain.py
    ├── train_mnist.py
    ├── evaluate_brain.py
    ├── evaluate_drawings.py
    ├── drawing_dataset.py
    ├── checkpoints/
    │   ├── brain_4stage/
    │   │   ├── best.pt
    │   │   └── latest.pt
    │   └── mnist_4stage/
    │       ├── best.pt
    │       └── latest.pt
    └── results/
```

## Important Files

| File | Purpose |
|---|---|
| `model.py` | Constructs the registration model |
| `train_brain.py` | Trains the brain MRI model |
| `train_mnist.py` | Trains the MNIST model |
| `drawing_dataset.py` | Handles dataset splitting and image pairing |
| `evaluate_brain.py` | Evaluates MRI registration |
| `evaluate_drawings.py` | Evaluates MNIST and Google Draw registration |
| `inspect_drawings.py` | Visualizes drawing datasets |
| `smoke_test_mnist.py` | Tests the MNIST training pipeline |

## Training

Train a new brain MRI model:

```bash
python -u train_brain.py --epochs 5 --batch-size 8 --stages 4
```

Resume training for 5 additional epochs:

```bash
python -u train_brain.py \
    --epochs 5 \
    --batch-size 8 \
    --stages 4 \
    --resume checkpoints/brain_4stage/latest.pt
```

Train a new MNIST model:

```bash
python -u train_mnist.py --epochs 5 --batch-size 8 --stages 4
```

Our final MRI and MNIST models were trained for 220 and
200 epochs, respectively.

Checkpoints are saved after each epoch:

- `best.pt`: Model with the lowest validation loss.
- `latest.pt`: Model from the most recent epoch.
- `training.csv`: Training and validation loss history.

**Warning:** Starting a new training run can overwrite
existing checkpoints. Back them up first.

```bash
cp -r checkpoints "checkpoints_backup_$(date +%Y%m%d_%H%M%S)"
```

## Evaluation

Evaluate the brain MRI model on one image pair:

```bash
python evaluate_brain.py --limit 1
```

Evaluate all 40 brain MRI test pairs:

```bash
python evaluate_brain.py
```

Evaluate a specific checkpoint:

```bash
python evaluate_brain.py \
    --checkpoint checkpoints/brain_4stage/latest.pt
```

Evaluate MNIST:

```bash
python evaluate_drawings.py --dataset mnist
```

Evaluate Google Draw:

```bash
python evaluate_drawings.py --dataset google_draw
```

Evaluate both datasets using the same MNIST-trained model:

```bash
python -u evaluate_drawings.py \
    --checkpoint checkpoints/mnist_4stage/best.pt \
    --dataset both
```

Use `--limit 4` to evaluate only four image pairs for
a quick demonstration.

Evaluation results are saved in `results/`, including
metrics CSV files and registration visualizations.

**Warning:** Rerunning evaluation overwrites existing metrics
and may overwrite previously generated figures.

## Inference
Example if we had new data in 
uniGradICON/datasets/lung
with two images:
```bash
python inference.py \
    --moving ../uniGradICON/datasets/lung/lung1.png \
    --fixed ../uniGradICON/datasets/lung/lung2.png \
    --model brain \
    --output results/lung_inference
```
Or we can explicitly choose the checkpoint
```bash
python inference.py \
    --moving ../uniGradICON/datasets/lung/lung1.png \
    --fixed ../uniGradICON/datasets/lung/lung2.png \
    --model brain \
    --checkpoint checkpoints/brain_4stage/best.pt \
    --output results/lung_inference
```
Or choose a different model

```bash
python inference.py \
    --moving ../uniGradICON/datasets/lung/lung1.png \
    --fixed ../uniGradICON/datasets/lung/lung2.png \
    --model mnist \
    --output results/lung_mnist_inference
```
## Experimental Results

| Metric | Brain MRI | MNIST | Google Draw |
|---|---:|---:|---:|
| Test pairs | 40 | 22 | 1041 |
| Dice before | 0.6413 | 0.7016 | 0.3465 |
| Dice after | 0.7729 | 0.8970 | 0.6144 |
| HD before | 4.7533 | 7.2840 | 10.2729 |
| HD after | 4.1187 | 3.8093 | 8.3535 |
| Negative Jacobians | 0% | 0% | 0% |

- Higher Dice scores indicate better segmentation overlap.
- Lower Hausdorff distances indicate better boundary alignment.
- Negative Jacobian determinants indicate local folding.
- Hausdorff distances are measured in pixels.

Google Draw was evaluated without additional training or
fine-tuning to investigate cross-domain generalization.

## References

- [uniGradICON Paper](https://arxiv.org/abs/2403.05780)
- [Original uniGradICON Repository](https://github.com/uncbiag/uniGradICON)
- [ICON Registration Library](https://github.com/uncbiag/ICON)

## Authors

Mckenzie Benham, Katrina, Will, Nikki

University of Virginia — Fall 2026
