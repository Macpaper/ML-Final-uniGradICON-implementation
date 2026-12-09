"""
Now that we have model.py, this is a quick test to see if it works on 4 brain image pairs.
Performs a smoke test of our four-stage registration model.

Trains the model on the same four brain image pairs for
10 iterations to verify that the forward pass, loss
calculation, backpropagation, and optimizer work correctly.

This is not a full training run. No model weights are saved.
You can just run it like
python smoke_test.py
Ideally, the loss decreases each iteration.
"""

import torch
import numpy as np

from model import make_model

path = (
    "../uniGradICON/datasets/brain/"
    "brain_train_image_final.npy"
)

images = np.load(path)

model = make_model(stages=4).cuda()
model.train()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.00005
)

# Temporarily assume the two images form a pair.
fixed = torch.from_numpy(
    images[:4, 0:1]
).float().cuda()

moving = torch.from_numpy(
    images[:4, 1:2]
).float().cuda()

print("Fixed:", fixed.shape)
print("Moving:", moving.shape)
# Perform 10 training iterations on the same batch.
# Verify that the model can learn and that the loss
# generally decreases without numerical or runtime errors.
for step in range(10):

    optimizer.zero_grad()

    result = model(moving, fixed)

    loss = result.all_loss

    loss.backward()

    optimizer.step()

    print(
        f"Step {step}: "
        f"Loss = {loss.item():.6f}"
    )
