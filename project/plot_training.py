'''
Plots the training. Pretty straightforward. Look at brain_training_loss.png
'''
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

data = np.genfromtxt(
    "checkpoints/brain_4stage/training.csv",
    delimiter=",",
    names=True
)

plt.figure(figsize=(10, 6))

plt.plot(
    data["epoch"],
    data["train_loss"],
    label="Training loss"
)

plt.plot(
    data["epoch"],
    data["validation_loss"],
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MRI Registration Training")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("brain_training_loss.png", dpi=150)
