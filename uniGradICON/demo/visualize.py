'''
This is for testing the ACTUAL original implementation of uniGradICON. But this is for its intended dataset - registration on 3D images.
So get moving images (RegLib_C01_1.nrrd) and register to fixed images (RegLib_C01_2.nrrd) and we get the warped image.
'''
import SimpleITK as sitk
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

moving = sitk.GetArrayFromImage(
    sitk.ReadImage("RegLib_C01_1.nrrd")
)

fixed = sitk.GetArrayFromImage(
    sitk.ReadImage("RegLib_C01_2.nrrd")
)

warped = sitk.GetArrayFromImage(
    sitk.ReadImage("warped.nrrd")
)

print("Moving:", moving.shape)
print("Fixed:", fixed.shape)
print("Warped:", warped.shape)

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

images = [moving, fixed, warped]
titles = ["Moving", "Fixed", "Warped Moving"]

for col, (img, title) in enumerate(zip(images, titles)):
    slices = [
        img[img.shape[0] // 2, :, :],
        img[:, img.shape[1] // 2, :],
        img[:, :, img.shape[2] // 2]
    ]

    for row, image_slice in enumerate(slices):
        axes[row, col].imshow(
            image_slice, cmap="gray", origin="lower"
        )
        axes[row, col].axis("off")

    axes[0, col].set_title(title)

plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
