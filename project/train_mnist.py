'''
same as train_brain.py but with MNIST
'''
import argparse
import csv
import time
from pathlib import Path
from drawing_dataset import (
    load_groups,
    split_groups,
    DrawingDataset
)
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
# -------------------
groups = load_groups(
    "./datasets/mnist"
)

train_groups, val_groups, test_groups = split_groups(
    groups, seed=42
)

train_dataset = DrawingDataset(train_groups)
val_dataset = DrawingDataset(val_groups)

train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False
)

print("Training pairs:", len(train_dataset))
print("Validation pairs:", len(val_dataset))
# -------------------------
# Construct model
# -------------------------

model = make_model(
    height=64,
    width=64,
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

output = Path(f"checkpoints/mnist_{args.stages}stage")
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

    for step, (fixed, moving) in enumerate(train_loader):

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

        for fixed, moving in val_loader:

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
