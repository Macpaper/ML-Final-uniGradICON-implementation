'''
quick smoke_test on mnist
'''
import torch

from torch.utils.data import DataLoader

from drawing_dataset import (
    load_groups,
    split_groups,
    DrawingDataset
)

from model import make_model


device = torch.device("cuda")

groups = load_groups(
    "../uniGradICON/datasets/mnist"
)

train, val, test = split_groups(groups)

dataset = DrawingDataset(train)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

model = make_model(
    height=64,
    width=64,
    stages=4
).to(device)

model.train()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=5e-5
)

fixed, moving = next(iter(loader))

fixed = fixed.to(device)
moving = moving.to(device)

print("Fixed:", fixed.shape)
print("Moving:", moving.shape)

for step in range(20):

    optimizer.zero_grad()

    result = model(moving, fixed)

    loss = result.all_loss

    loss.backward()

    optimizer.step()

    print(
        f"Step {step}: "
        f"Loss = {loss.item():.6f}"
    )
