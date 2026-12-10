'''
The following script trains the model using shuffled batches, reserves a validation set, records losses, and saves checkpoints.
EXAMPLE USAGE:
python -u train_brain.py --epochs 1 --batch-size 8 --stages 4
To see if its using GPU here,
watch -n 2 nvidia-smi
for bigger training,
python -u train_brain.py \
    --epochs 20 \
    --batch-size 8 \
    --stages 4 \
    --resume checkpoints/brain_4stage/latest.pt
    
Batch size is the number of training samples that the model processes before performing one update to its weights.
In our case, a training sample is a pair of images
With a batch size of 8, we simultaneously feed the model 8 moving images and 8 fixed images. We calculate the loss across those pairs and perform one optimizer update.
Epoch: One pass through the training dataset
uses unsupervised learning.
The script:
1. Loads the supplied fixed/moving brain image pairs.
2. Splits the data into 90% training and 10% validation.
3. Constructs the registration model and Adam optimizer.
4. Trains using LNCC similarity and gradient inverse-consistency loss.
5. Evaluates validation loss after each epoch.
6. Saves the latest and best-performing model checkpoints.
7. Records training statistics in a CSV file.

Training can be resumed from a saved checkpoint.

Segmentation masks and the separate test dataset are not used
during training. They are reserved for final evaluation.
'''
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import make_model


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--stages", type=int, default=4)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument(
    "--dataset-dir",
    type=Path,
    default=Path("./datasets/"),
    help="Path to the datasets directory"
)
args = parser.parse_args()

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda")

# -------------------------
# Load training data
# -------------------------

path = args.dataset_dir / "brain" / "brain_train_image_final.npy"

images = torch.from_numpy(np.load(path)).float()

# Preserve the supplied image pairs.
fixed = images[:, 0:1]
moving = images[:, 1:2]

# Reserve 10% for validation.
indices = torch.randperm(len(images))

n_val = int(0.1 * len(images))

val_indices = indices[:n_val]
train_indices = indices[n_val:]

train_dataset = TensorDataset(
    moving[train_indices],
    fixed[train_indices]
)

val_dataset = TensorDataset(
    moving[val_indices],
    fixed[val_indices]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=True,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    pin_memory=True
)

print("Training pairs:", len(train_dataset))
print("Validation pairs:", len(val_dataset))

# -------------------------
# Construct model
# -------------------------

model = make_model(
    height=100,
    width=76,
    stages=args.stages
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=args.lr
)

start_epoch = 0
best_val = float("inf")

if args.resume:
    checkpoint = torch.load(
        args.resume,
        map_location=device
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_epoch = checkpoint["epoch"]
    best_val = checkpoint["best_val"]

# -------------------------
# Output directories
# -------------------------

output = Path(f"checkpoints/brain_{args.stages}stage")
output.mkdir(parents=True, exist_ok=True)

log_path = output / "training.csv"

if not args.resume or not log_path.exists():
    with open(log_path, "w") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "similarity_loss",
            "inverse_consistency_loss",
            "validation_loss",
            "seconds"
        ])

# -------------------------
# Training
# -------------------------

for epoch in range(start_epoch, start_epoch + args.epochs):

    start_time = time.time()

    model.train()

    total_loss = 0.0
    total_similarity = 0.0
    total_ic = 0.0

    for step, (moving, fixed) in enumerate(train_loader):

        moving = moving.to(device)
        fixed = fixed.to(device)

        optimizer.zero_grad()

        result = model(moving, fixed)

        loss = result.all_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_similarity += result.similarity_loss.item()
        total_ic += result.inverse_consistency_loss.item()

        if step % 20 == 0:
            print(
                f"Epoch {epoch + 1}, "
                f"Batch {step}/{len(train_loader)}, "
                f"Loss: {loss.item():.6f}",
                flush=True
            )

    train_loss = total_loss / len(train_loader)
    sim_loss = total_similarity / len(train_loader)
    ic_loss = total_ic / len(train_loader)

    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    val_loss = 0.0
    val_count = 0

    with torch.no_grad():

        for moving, fixed in val_loader:

            moving = moving.to(device)
            fixed = fixed.to(device)

            result = model(moving, fixed)

            val_loss += result.all_loss.item() * len(moving)
            val_count += len(moving)

    val_loss /= val_count

    elapsed = time.time() - start_time

    print(
        f"\nEpoch {epoch + 1} complete\n"
        f"Training loss: {train_loss:.6f}\n"
        f"Similarity loss: {sim_loss:.6f}\n"
        f"Inverse consistency: {ic_loss:.6f}\n"
        f"Validation loss: {val_loss:.6f}\n"
        f"Time: {elapsed:.1f} seconds\n",
        flush=True
    )

    improved = val_loss < best_val

    if improved:
        best_val = val_loss

    # -------------------------
    # Save checkpoints
    # -------------------------

    checkpoint = {
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val": best_val,
        "stages": args.stages
    }

    torch.save(checkpoint, output / "latest.pt")

    if improved:
        torch.save(checkpoint, output / "best.pt")
        print("Saved new best model.", flush=True)

    with open(log_path, "a") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            train_loss,
            sim_loss,
            ic_loss,
            val_loss,
            elapsed
        ])
