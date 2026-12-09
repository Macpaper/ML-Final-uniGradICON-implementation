'''
NOW THAT WE HAVE TRAINED OUR DATA IN train_brain.py
We test our newly trained model on test images. evaluate.
This file:
loads our trained model
does registration on test images
measures how well it did using various measurement methods (dice, hausdorff, jacobian determinant)
IMPORTANT FOR RESULTS. In the report we need to use formulas used here

For each test pair:
1. Predict a spatial transformation using the trained model.
2. Warp the moving image to align with the fixed image.
3. Apply the same transformation to the moving segmentation mask.
4. Calculate Dice and Hausdorff distance before and after registration.
5. Calculate Jacobian determinants to evaluate transformation regularity.
Saves numerical results to metrics.csv and visualizes the first
four registration examples.
QUESTIONS TO KNOW ANSWER TO: Why do we have BOTH Hausdorff and DICE score? Why not just DICE if they both measure alignment?
Why do we care about negative Jacobian?
'''
import argparse
import csv
from pathlib import Path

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

from model import make_model


# -------------------------
# Arguments
# -------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    default="checkpoints/brain_4stage/best.pt"
)

parser.add_argument("--limit", type=int, default=40)

args = parser.parse_args()

device = torch.device("cuda")

output = Path("results/brain")
output.mkdir(parents=True, exist_ok=True)


# -------------------------
# Evaluation metrics
# -------------------------

# get dice score - remember, this measures overlap between corresponding regions.
# perfect overlap = 1, no overlap = 0
# so higher score (closer to 1) is better
def dice(a, b):

    denominator = a.sum() + b.sum()

    if denominator == 0:
        return np.nan

    return 2 * np.logical_and(a, b).sum() / denominator

# HAUSDORFF DISTANCE - measures how far apart two subsets of a metric space are from each other by finding the greatest distance from any point in one set to its nearest point in the other set
# basically, measures how bad an overlap is. Imagine 2 regions that should be aligned - this measures how far apart their boundaries are in the worst case.
# We want this number to be smaller after training
# better to look up images of this
# https://en.wikipedia.org/wiki/Hausdorff_distance
# https://scikit-image.org/docs/0.25.x/auto_examples/segmentation/plot_hausdorff_distance.html
# https://cgm.cs.mcgill.ca/~godfried/teaching/cg-projects/98/normand/main.html (if u have time good explanation but long)
# We care about this because just knowing DICE isn't enough. Imagine two scenarios:
# In the first, two images are very closely aligned and have a DICE score of 0.95. The boundaries align almost perfectly
# In the second, the two images are very closely aligned and also have DICE of 0.95. Except one tiny part of the boundary is stretched very far from the target
# The DICE score matches. Hausdorff measures how *neatly the boundaries align*. 
# Limitation of this is that even a single pixel of the warped image with a great offset will give you a bad Hausdorff score because it calculates maximum of any displacement
# Some papers calculate 95th percentile of Hausdorff or HD95 to make up for this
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

# IMPORTANT - this is explained in our report.
# Determinant in linear algebra measures how much a transformation "scales" space
# IE - if determinant is 0, that means space is compressed by 1 dimension
# If determinant is 1, then the "size" of any patch of space doesn't change
# If determinant is greater than 1, that indicates space 'expansion'
# If determinant is less than 1, that indicates spatial folding. 
# Jacobian is the derivative of matrix
# We don't want this to be negative because we don't want image folding
# Good explanations:
# https://www.youtube.com/watch?v=Ip3X9LOh2dk explains determinant
# https://www.youtube.com/watch?v=p46QWyHQE6M jacobian determinant
def jacobian_determinant(transform, spacing):

    # transform shape: [2, H, W]
    # Coordinates follow ICON's spatial axis ordering.

    phi_0 = transform[0]
    phi_1 = transform[1]

    # gradient is derivative
    d0_d0, d0_d1 = np.gradient(
        phi_0, spacing[0], spacing[1]
    )

    d1_d0, d1_d1 = np.gradient(
        phi_1, spacing[0], spacing[1]
    )
    # determinant calculation
    return d0_d0 * d1_d1 - d0_d1 * d1_d0


# -------------------------
# Load test data
# -------------------------
data_dir = Path("../uniGradICON/datasets/brain")

images = np.load(
    data_dir / "brain_test_image_for_registration.npy"
)

labels = np.load(
    data_dir / "brain_test_label_for_registration.npy"
)


# -------------------------
# Load trained model
# -------------------------
# LOAD THE MODEL WE TRAINED IN CHECKPOINTS. 
checkpoint = torch.load(
    args.checkpoint,
    map_location=device
)

# CREATES A NEW model OBJECT
model = make_model(
    height=100,
    width=76,
    stages=checkpoint["stages"]
).to(device)

# LOADS OUR EXISTING CHECKPOINT WITH TRAINED WEIGHTS INTO THAT MODEL OBJECT
model.load_state_dict(checkpoint["model"])
model.eval()

identity = model.identity_map[0].cpu().numpy()

identity_jac = jacobian_determinant(
    identity,
    model.spacing
)

print("Identity Jacobian min:", identity_jac.min())
print("Identity Jacobian max:", identity_jac.max())
assert np.allclose(identity_jac, 1.0, atol=1e-4)


scaled = identity.copy()

scaled[0] *= 2
scaled[1] *= 3

scaled_jac = jacobian_determinant(
    scaled,
    model.spacing
)

assert np.allclose(scaled_jac, 6.0, atol=1e-4)

print("Scaling Jacobian test passed")

print("Loaded epoch:", checkpoint["epoch"])


# -------------------------
# Visualization
# -------------------------

def visualize(
    index,
    moving,
    fixed,
    warped,
    moving_mask,
    fixed_mask,
    warped_mask,
    transform,
    displacement,
    detjac
):

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    axes[0, 0].imshow(moving, cmap="gray")
    axes[0, 0].set_title("Moving image")

    axes[0, 1].imshow(fixed, cmap="gray")
    axes[0, 1].set_title("Fixed image")

    axes[0, 2].imshow(warped, cmap="gray")
    axes[0, 2].set_title("Warped image")

    # Display displacement vectors in pixel units.
    h, w = moving.shape

    y, x = np.mgrid[0:h:5, 0:w:5]

    dy = displacement[0, ::5, ::5] * (h - 1)
    dx = displacement[1, ::5, ::5] * (w - 1)

    axes[0, 3].imshow(fixed, cmap="gray")

    axes[0, 3].quiver(
        x, y, dx, dy,
        color="red",
        angles="xy",
        scale_units="xy",
        scale=1
    )

    axes[0, 3].set_title("Sampling displacement")

    axes[1, 0].imshow(
        moving_mask, cmap="tab10", vmin=0, vmax=4
    )
    axes[1, 0].set_title("Moving mask")

    axes[1, 1].imshow(
        fixed_mask, cmap="tab10", vmin=0, vmax=4
    )
    axes[1, 1].set_title("Fixed mask")

    axes[1, 2].imshow(
        warped_mask, cmap="tab10", vmin=0, vmax=4
    )
    axes[1, 2].set_title("Warped mask")

    im = axes[1, 3].imshow(
        detjac,
        cmap="coolwarm",
        vmin=0,
        vmax=2
    )

    axes[1, 3].set_title("Jacobian determinant")

    fig.colorbar(im, ax=axes[1, 3])

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output / f"example_{index}.png",
        dpi=150
    )

    plt.close(fig)


# -------------------------
# Evaluate registration
# -------------------------

rows = []
# PERFORMS REGISTATION ON TEST IMAGES!!!!!!!!!
with torch.no_grad():

    for i in range(min(args.limit, len(images))):

        fixed = torch.from_numpy(
            images[i, 0]
        )[None, None].float().to(device)

        moving = torch.from_numpy(
            images[i, 1]
        )[None, None].float().to(device)

        fixed_mask = labels[i, 0]
        moving_mask = labels[i, 1]

        moving_mask_tensor = torch.from_numpy(
            moving_mask
        )[None, None].float().to(device)

        # Predict transformation.
        result = model(moving, fixed)

        transform = model.phi_AB_vectorfield

        warped = (
            model.warped_image_A[0, 0]
            .cpu().numpy()
        )

        # Apply the same transformation to the mask.
        # Interpolation order 0 = nearest neighbor.
        # WE FOUND A TRANSFORMATION FOR THE GRAYSCALE IMAGE.
        # THIS JUST APPLIES THAT SAME EXACT TRANSFORMATION TO THE SEGMENTATION MASK
        # Then we can compare this with the fixed mask and compare evaluation metrics (dice, hausdorff, etc)
        warped_mask = compute_warped_image_multiNC(
            moving_mask_tensor,
            transform,
            model.spacing,
            0
        )

        warped_mask = (
            warped_mask[0, 0]
            .cpu().numpy()
            .astype(np.uint8)
        )

        # Extract transformation and displacement.
        displacement = (
            transform - model.identity_map
        )[0].cpu().numpy()

        transform = transform[0].cpu().numpy()

        detjac = jacobian_determinant(
            transform,
            model.spacing
        )
        print(f"Min Jacobian: {detjac.min():.6f}, "f"Max Jacobian: {detjac.max():.6f}")
        ######################################################
        # IMPORTANT HERE
        ######################################################
        # Basically calculates WHAT PERCENT of our pixels were folded
        # We want this to be 0
        # Our results actually just give 0 so there's no folding
        negative_jac = 100 * np.mean(detjac < 0)

        # Evaluate each foreground segmentation class.
        before_dice = []
        after_dice = []

        before_hd = []
        after_hd = []

        for label in range(1, 5):

            a = moving_mask == label
            b = fixed_mask == label
            c = warped_mask == label

            before_dice.append(dice(a, b))
            after_dice.append(dice(c, b))

            before_hd.append(hausdorff(a, b))
            after_hd.append(hausdorff(c, b))

        row = [
            i,
            np.nanmean(before_dice),
            np.nanmean(after_dice),
            np.nanmean(before_hd),
            np.nanmean(after_hd),
            negative_jac
        ]

        rows.append(row)

        print(
            f"Pair {i:02d}: "
            f"Dice {row[1]:.4f} -> {row[2]:.4f}, "
            f"HD {row[3]:.2f} -> {row[4]:.2f}, "
            f"NegJac {row[5]:.4f}%"
        )

        if i < 4:

            visualize(
                i,
                images[i, 1],
                images[i, 0],
                warped,
                moving_mask,
                fixed_mask,
                warped_mask,
                transform,
                displacement,
                detjac
            )


# -------------------------
# Save numerical results
# -------------------------

with open(output / "metrics.csv", "w") as f:

    writer = csv.writer(f)

    writer.writerow([
        "pair",
        "dice_before",
        "dice_after",
        "hd_before",
        "hd_after",
        "negative_jacobian_percent"
    ])

    writer.writerows(rows)


# -------------------------
# Print summary
# -------------------------

results = np.array(rows)

print("\nFINAL RESULTS")
reflected = identity.copy()

reflected[0] = 1.0 - reflected[0]

reflected_jac = jacobian_determinant(
    reflected,
    model.spacing
)

assert np.allclose(
    reflected_jac, -1.0, atol=1e-4
)

print("Reflection Jacobian test passed")

print("Pairs evaluated:", len(results))

print("Dice before:", np.nanmean(results[:, 1]))
print("Dice after: ", np.nanmean(results[:, 2]))

print("HD before:", np.nanmean(results[:, 3]))
print("HD after: ", np.nanmean(results[:, 4]))

print("Negative Jacobian %:",
      np.nanmean(results[:, 5]))

print("\nResults saved to:", output)

