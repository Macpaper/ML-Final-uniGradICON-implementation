import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from model import make_model
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt
)

from icon_registration.mermaidlite import (
    compute_warped_image_multiNC
)

# -------------------------
# Arguments
# -------------------------

parser = argparse.ArgumentParser()

parser.add_argument("--moving", required=True)
parser.add_argument("--fixed", required=True)

parser.add_argument(
    "--model",
    choices=["brain", "mnist"],
    default="brain"
)

parser.add_argument("--checkpoint", default=None)

parser.add_argument(
    "--output",
    default="results/inference"
)
parser.add_argument(
    "--threshold",
    type=float,
    default=0.5,
    help="Foreground threshold for drawing segmentation masks"
)
args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------
# Model configuration
# -------------------------

if args.model == "brain":
    height, width = 100, 76
else:
    height, width = 64, 64

checkpoint_path = args.checkpoint

if checkpoint_path is None:
    checkpoint_path = (
        f"checkpoints/{args.model}_4stage/best.pt"
    )

output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)


# -------------------------
# Load and preprocess images
# -------------------------

def load_image(path):

    path = Path(path)

    if path.suffix.lower() == ".npy":
        image = np.load(path)
    else:
        image = np.asarray(
            Image.open(path).convert("L")
        )

    image = np.asarray(image, dtype=np.float32)
    image = np.squeeze(image)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D image, got {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError("Image contains invalid values")

    # Normalize intensities to [0, 1]
    minimum = image.min()
    maximum = image.max()

    image = (
        (image - minimum) /
        max(maximum - minimum, 1e-8)
    )

    # [H, W] -> [1, 1, H, W]
    image = torch.from_numpy(image)[None, None]

    image = F.interpolate(
        image,
        size=(height, width),
        mode="bilinear",
        align_corners=False
    )

    return image.to(device)


# -------------------------
# Jacobian determinant
# -------------------------

def jacobian_determinant(transform, spacing):

    phi_0 = transform[0]
    phi_1 = transform[1]

    d0_d0, d0_d1 = np.gradient(
        phi_0, spacing[0], spacing[1]
    )

    d1_d0, d1_d1 = np.gradient(
        phi_1, spacing[0], spacing[1]
    )

    return (
        d0_d0 * d1_d1 -
        d0_d1 * d1_d0
    )

def dice(a, b):

    denominator = a.sum() + b.sum()

    if denominator == 0:
        return np.nan

    return 2 * np.logical_and(a, b).sum() / denominator


def hausdorff(a, b):

    if not a.any() and not b.any():
        return np.nan

    if not a.any() or not b.any():
        return np.inf

    boundary_a = a ^ binary_erosion(a)
    boundary_b = b ^ binary_erosion(b)

    distance_a = distance_transform_edt(~boundary_a)
    distance_b = distance_transform_edt(~boundary_b)

    return max(
        distance_b[boundary_a].max(),
        distance_a[boundary_b].max()
    )


# -------------------------
# Load trained model
# -------------------------

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

stages = checkpoint["stages"]

model = make_model(
    height=height,
    width=width,
    stages=stages
).to(device)

model.load_state_dict(checkpoint["model"])
model.eval()

print("Device:", device)
print("Checkpoint:", checkpoint_path)
print("Loaded epoch:", checkpoint["epoch"])
print("Stages:", stages)
print("Image dimensions:", height, width)


# -------------------------
# Perform inference
# -------------------------

moving = load_image(args.moving)
fixed = load_image(args.fixed)

with torch.no_grad():

    result = model(moving, fixed)

    transform = (
        model.phi_AB_vectorfield[0]
        .detach().cpu().numpy()
    )

    warped = (
        model.warped_image_A[0, 0]
        .detach().cpu().numpy()
    )

    identity = (
        model.identity_map[0]
        .detach().cpu().numpy()
    )

moving_np = moving[0, 0].cpu().numpy()
fixed_np = fixed[0, 0].cpu().numpy()

displacement = transform - identity

detjac = jacobian_determinant(
    transform,
    model.spacing
)

negative_percent = 100 * np.mean(detjac < 0)

mse_before = np.mean(
    (moving_np - fixed_np) ** 2
)

mse_after = np.mean(
    (warped - fixed_np) ** 2
)

# -------------------------
# Drawing segmentation metrics
# -------------------------

if args.model == "mnist":

    # Generate binary foreground masks.
    moving_mask = moving_np > args.threshold
    fixed_mask = fixed_np > args.threshold

    moving_mask_tensor = (
        moving > args.threshold
    ).float()

    # Apply the predicted transformation to the mask.
    with torch.no_grad():

        warped_mask = compute_warped_image_multiNC(
            moving_mask_tensor,
            model.phi_AB_vectorfield,
            model.spacing,
            0
        )

    warped_mask = (
        warped_mask[0, 0].cpu().numpy() > 0.5
    )

    # Calculate Dice.
    dice_before = dice(moving_mask, fixed_mask)
    dice_after = dice(warped_mask, fixed_mask)

    # Calculate Hausdorff distance.
    hd_before = hausdorff(moving_mask, fixed_mask)
    hd_after = hausdorff(warped_mask, fixed_mask)


# -------------------------
# Print results
# -------------------------

print("\nInference results")
print("-------------------------")

print("Similarity loss:", result.similarity_loss.item())
print("Total loss:", result.all_loss.item())

print("MSE before:", mse_before)
print("MSE after:", mse_after)

print("Negative Jacobians (%):", negative_percent)
print("Minimum Jacobian:", detjac.min())
print("Maximum Jacobian:", detjac.max())

if args.model == "mnist":

    print("Dice before:", dice_before)
    print("Dice after:", dice_after)

    print("HD before:", hd_before)
    print("HD after:", hd_after)


# -------------------------
# Save numerical outputs
# -------------------------

np.save(output / "transform.npy", transform)
np.save(output / "displacement.npy", displacement)
np.save(output / "warped.npy", warped)
np.save(output / "jacobian.npy", detjac)

plt.imsave(
    output / "warped.png",
    warped,
    cmap="gray",
    vmin=0,
    vmax=1
)


# -------------------------
# Visualization
# -------------------------

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

axes[0, 0].imshow(moving_np, cmap="gray")
axes[0, 0].set_title("Moving image")

axes[0, 1].imshow(fixed_np, cmap="gray")
axes[0, 1].set_title("Fixed image")

axes[0, 2].imshow(warped, cmap="gray")
axes[0, 2].set_title("Warped moving image")

axes[1, 0].imshow(
    np.abs(fixed_np - warped),
    cmap="hot"
)
axes[1, 0].set_title("Absolute registration error")

# Convert normalized displacement to pixels
dy = displacement[0] * (height - 1)
dx = displacement[1] * (width - 1)

y, x = np.mgrid[0:height:5, 0:width:5]

axes[1, 1].imshow(fixed_np, cmap="gray")

axes[1, 1].quiver(
    x, y,
    dx[::5, ::5],
    dy[::5, ::5],
    color="red",
    angles="xy",
    scale_units="xy",
    scale=1
)

axes[1, 1].set_title("Sampling displacement field")

im = axes[1, 2].imshow(
    detjac,
    cmap="coolwarm",
    vmin=0,
    vmax=2
)

axes[1, 2].set_title(
    f"Jacobian ({negative_percent:.3f}% negative)"
)

fig.colorbar(im, ax=axes[1, 2])

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    output / "registration.png",
    dpi=150
)

plt.close()

print("\nResults saved to:", output)

