'''
same idea as evaluate_brain.py but now on MNIST and draw 
testing to see how well it worked and calculating evaluation metrics (DICE, hd, neg jac)
python evaluate_drawings.py \
    --dataset mnist \
    --limit 4
'''
import argparse
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt
)

from icon_registration.mermaidlite import (
    compute_warped_image_multiNC
)

from drawing_dataset import (
    load_groups,
    split_groups,
    DrawingDataset
)

from model import make_model


# -------------------------
# Arguments
# -------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    default="checkpoints/mnist_4stage/best.pt"
)

parser.add_argument(
    "--dataset",
    choices=["mnist", "google_draw", "both"],
    default="both"
)

parser.add_argument(
    "--dataset-dir",
    type=Path,
    default=Path("./datasets"),
    help="Path to the datasets directory"
)

parser.add_argument("--limit", type=int, default=None)

parser.add_argument(
    "--threshold",
    type=float,
    default=0.5
)

args = parser.parse_args()

device = torch.device("cuda")

torch.manual_seed(42)
np.random.seed(42)


# -------------------------
# Evaluation metrics
# -------------------------

def dice(a, b):

    denominator = a.sum() + b.sum()

    if denominator == 0:
        return np.nan

    return (
        2 * np.logical_and(a, b).sum()
        / denominator
    )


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


def jacobian_determinant(transform, spacing):

    phi_0 = transform[0]
    phi_1 = transform[1]

    d0_d0, d0_d1 = np.gradient(
        phi_0, spacing[0], spacing[1]
    )

    d1_d0, d1_d1 = np.gradient(
        phi_1, spacing[0], spacing[1]
    )

    return d0_d0 * d1_d1 - d0_d1 * d1_d0


# -------------------------
# Load trained MNIST model
# -------------------------

# load your model
checkpoint = torch.load(
    args.checkpoint,
    map_location=device
)

model = make_model(
    height=64,
    width=64,
    stages=checkpoint["stages"]
).to(device)

model.load_state_dict(checkpoint["model"])
model.eval()

print("Loaded MNIST epoch:", checkpoint["epoch"])


# -------------------------
# Jacobian sanity tests
# -------------------------

identity = model.identity_map[0].cpu().numpy()

identity_jac = jacobian_determinant(
    identity,
    model.spacing
)

print("Identity Jacobian min:", identity_jac.min())
print("Identity Jacobian max:", identity_jac.max())

assert np.allclose(
    identity_jac, 1.0, atol=1e-4
)

scaled = identity.copy()

scaled[0] *= 2
scaled[1] *= 3

scaled_jac = jacobian_determinant(
    scaled,
    model.spacing
)

assert np.allclose(
    scaled_jac, 6.0, atol=1e-4
)

print("Scaling Jacobian test passed")


# -------------------------
# Visualization
# -------------------------

PANEL_TITLES = [
    "Moving image", "Fixed image", "Warped moving image",
    "Deformation field", "Transformation map", "Jacobian determinant map",
    "Original moving mask", "Fixed reference mask", "Deformed moving mask"
]


def draw_panels(axes, moving, fixed, warped, moving_mask, fixed_mask,
                warped_mask, transform, displacement, detjac, jac_vmin, jac_vmax):
    h, w = moving.shape
    axes[0].imshow(moving, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(fixed, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(warped, cmap="gray", vmin=0, vmax=1)

    # ICON maps fixed-grid coordinates to moving-image sampling coordinates.
    y, x = np.mgrid[0:h:4, 0:w:4]
    dy = displacement[0, ::4, ::4] / model.spacing[0]
    dx = displacement[1, ::4, ::4] / model.spacing[1]
    axes[3].imshow(fixed, cmap="gray", vmin=0, vmax=1)
    axes[3].quiver(x, y, dx, dy, color="red", angles="xy",
                   scale_units="xy", scale=1)

    # Plot the transformed coordinate grid in pixel units.
    ty = transform[0] / model.spacing[0]
    tx = transform[1] / model.spacing[1]
    for r in sorted(set(range(0, h, 4)) | {h - 1}):
        axes[4].plot(tx[r, :], ty[r, :], color="black", linewidth=0.6)
    for c in sorted(set(range(0, w, 4)) | {w - 1}):
        axes[4].plot(tx[:, c], ty[:, c], color="black", linewidth=0.6)
    axes[4].set_aspect("equal")
    axes[4].invert_yaxis()

    # Display actual signed determinants, not a binary folding mask.
    im = axes[5].imshow(detjac, cmap="coolwarm", vmin=jac_vmin, vmax=jac_vmax)
    for ax, mask in zip(axes[6:9], [moving_mask, fixed_mask, warped_mask]):
        ax.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for ax in axes:
        ax.axis("off")
    return im


def save_visualizations(output, name, examples, combined):
    if not examples:
        return
    radius = max(1.0, max(float(np.max(np.abs(e[-1] - 1)))
                          for _, _, e in examples))
    jac_vmin, jac_vmax = 1 - radius, 1 + radius
    for index, group, example in examples:
        fig, axes = plt.subplots(3, 3, figsize=(12, 12), constrained_layout=True)
        im = draw_panels(axes.ravel(), *example, jac_vmin, jac_vmax)
        for ax, title in zip(axes.ravel(), PANEL_TITLES):
            ax.set_title(title)
        fig.colorbar(im, ax=axes[1, 2], shrink=0.8, label="Det(J)")
        fig.suptitle(f"{name} — {group} — Pair {index}")
        fig.savefig(output / f"example_{index}.png", dpi=200)
        plt.close(fig)

    if len(combined) == 4:
        fig, axes = plt.subplots(4, 9, figsize=(24, 12), constrained_layout=True)
        for r, (index, group, example) in enumerate(combined):
            im = draw_panels(axes[r], *example, jac_vmin, jac_vmax)
            axes[r, 0].text(-0.08, 0.5, f"{group} / Pair {index}",
                            transform=axes[r, 0].transAxes,
                            rotation=90, va="center", ha="right", fontsize=9)
        for ax, title in zip(axes[0], PANEL_TITLES):
            ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=axes[:, 5], shrink=0.65, label="Det(J)")
        fig.suptitle(f"{name}: four representative test pairs")
        path = output / f"{name}_registration_4x9.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Combined figure saved:", path)


# -------------------------
# Summary metrics
# -------------------------

metric_names = [
    "dice_before",
    "dice_after",
    "hd_before",
    "hd_after",
    "negative_jacobian_percent"
]


def summarize(rows):

    return [
        np.nanmean([row[name] for row in rows])
        for name in metric_names
    ]


# -------------------------
# Evaluate a dataset
# -------------------------

def evaluate_dataset(name, dataset):

    output = Path("results") / name
    output.mkdir(parents=True, exist_ok=True)

    rows = []

    category_rows = defaultdict(list)

    # Save one visual example from each category.
    visualized_categories = set()
    category_examples = []
    fallback_examples = []

    n = len(dataset)

    if args.limit is not None:
        n = min(n, args.limit)

    print(f"\nEvaluating {name}: {n} pairs")

    with torch.no_grad():

        for i in range(n):

            fixed, moving = dataset[i]

            fixed_path, moving_path, group = (
                dataset.pairs[i]
            )

            # For MNIST, combine subtype results
            # under their corresponding digit.
            category = group.split("/")[0]

            fixed = fixed.unsqueeze(0).to(device)
            moving = moving.unsqueeze(0).to(device)

            fixed_image = fixed[0, 0].cpu().numpy()
            moving_image = moving[0, 0].cpu().numpy()

            # Generate binary foreground masks.
            fixed_mask = fixed_image > args.threshold
            moving_mask = moving_image > args.threshold

            moving_mask_tensor = (
                moving > args.threshold
            ).float()

            # Predict transformation.
            result = model(moving, fixed)

            transform = model.phi_AB_vectorfield

            warped = (
                model.warped_image_A[0, 0]
                .cpu().numpy()
            )

            # Warp the binary mask using
            # nearest-neighbor interpolation.
            warped_mask = compute_warped_image_multiNC(
                moving_mask_tensor,
                transform,
                model.spacing,
                0
            )

            warped_mask = (
                warped_mask[0, 0]
                .cpu().numpy() > 0.5
            )

            # Calculate displacement and Jacobian.
            displacement = (
                transform - model.identity_map
            )[0].cpu().numpy()

            transform = transform[0].cpu().numpy()

            detjac = jacobian_determinant(
                transform,
                model.spacing
            )

            negative_jac = 100 * np.mean(detjac < 0)

            # Calculate registration accuracy.
            row = {
                "pair": i,
                "category": category,
                "group": group,
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),

                "dice_before": dice(
                    moving_mask, fixed_mask
                ),

                "dice_after": dice(
                    warped_mask, fixed_mask
                ),

                "hd_before": hausdorff(
                    moving_mask, fixed_mask
                ),

                "hd_after": hausdorff(
                    warped_mask, fixed_mask
                ),

                "negative_jacobian_percent":
                    negative_jac,

                "min_jacobian": detjac.min(),
                "max_jacobian": detjac.max()
            }

            rows.append(row)
            category_rows[category].append(row)

            if i % 20 == 0 or i == n - 1:

                print(
                    f"Pair {i + 1}/{n} ({group}): "
                    f"Dice {row['dice_before']:.4f}"
                    f" -> {row['dice_after']:.4f}, "
                    f"HD {row['hd_before']:.2f}"
                    f" -> {row['hd_after']:.2f}, "
                    f"NegJac {negative_jac:.4f}%",
                    flush=True
                )

            # Keep one example per category, plus up to four early pairs
            # as fallback if fewer than four categories are evaluated.
            if category not in visualized_categories or i < 4:
                example = (i, group, tuple(np.array(a, copy=True) for a in (
                    moving_image, fixed_image, warped, moving_mask,
                    fixed_mask, warped_mask, transform, displacement, detjac
                )))
                if i < 4:
                    fallback_examples.append(example)
                if category not in visualized_categories:
                    category_examples.append(example)
                    visualized_categories.add(category)

    combined = category_examples[:4]
    selected = {e[0] for e in combined}
    for example in fallback_examples:
        if len(combined) == 4:
            break
        if example[0] not in selected:
            combined.append(example)
            selected.add(example[0])

    # Preserve individual category examples and save any fallback rows too.
    individual = category_examples + [e for e in combined
                                      if e[0] not in {c[0] for c in category_examples}]
    save_visualizations(output, name, individual, combined)

    # -------------------------
    # Save individual results
    # -------------------------

    if not rows:
        raise ValueError("No pairs were evaluated.")

    with open(output / "metrics.csv", "w") as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    # -------------------------
    # Category-level results
    # -------------------------

    summaries = []

    print(f"\n{name.upper()} CATEGORY RESULTS")

    for category, items in sorted(
        category_rows.items()
    ):

        values = summarize(items)

        summaries.append([
            category,
            len(items),
            *values
        ])

        print(
            f"{category}: "
            f"Pairs={len(items)}, "
            f"Dice {values[0]:.4f}"
            f" -> {values[1]:.4f}, "
            f"HD {values[2]:.4f}"
            f" -> {values[3]:.4f}, "
            f"NegJac={values[4]:.4f}%"
        )

    overall = summarize(rows)

    # Give every category equal weight.
    balanced = np.nanmean(
        np.array([row[2:] for row in summaries]),
        axis=0
    )

    with open(output / "summary.csv", "w") as f:

        writer = csv.writer(f)

        writer.writerow([
            "category",
            "pairs",
            *metric_names
        ])

        writer.writerows(summaries)

        writer.writerow([
            "overall",
            len(rows),
            *overall
        ])

        writer.writerow([
            "category_balanced",
            len(rows),
            *balanced
        ])

    # -------------------------
    # Print overall results
    # -------------------------

    print(f"\n{name.upper()} FINAL RESULTS")

    print("Pairs evaluated:", len(rows))

    for metric, value in zip(
        metric_names, overall
    ):
        print(f"{metric}: {value:.6f}")

    print("\nCategory-balanced results:")

    for metric, value in zip(
        metric_names, balanced
    ):
        print(f"{metric}: {value:.6f}")

    print("\nResults saved to:", output)

    return overall


# -------------------------
# Load evaluation datasets
# -------------------------

data_dir = Path("./datasets")

all_results = []

if args.dataset in ["mnist", "both"]:

    groups = load_groups(data_dir / "mnist")

    train, val, test = split_groups(
        groups, seed=42
    )

    dataset = DrawingDataset(test)

    results = evaluate_dataset(
        "mnist", dataset
    )

    all_results.append([
        "mnist", *results
    ])


if args.dataset in ["google_draw", "both"]:

    groups = load_groups(
        data_dir / "google_draw"
    )

    dataset = DrawingDataset(groups)

    results = evaluate_dataset(
        "google_draw", dataset
    )

    all_results.append([
        "google_draw", *results
    ])


# -------------------------
# Combined comparison table
# -------------------------

output = Path("results")
output.mkdir(exist_ok=True)

with open(output / "drawing_comparison.csv", "w") as f:

    writer = csv.writer(f)

    writer.writerow([
        "dataset",
        *metric_names
    ])

    writer.writerows(all_results)
