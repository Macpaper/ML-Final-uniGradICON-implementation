from pathlib import Path
import torch

output = Path("pretrained")
output.mkdir(exist_ok=True)

for name in ["brain", "mnist"]:

    source = Path(f"checkpoints/{name}_4stage/best.pt")

    checkpoint = torch.load(
        source,
        map_location="cpu"
    )

    lightweight = {
        "model": checkpoint["model"],
        "epoch": checkpoint["epoch"],
        "stages": checkpoint["stages"],
        "best_val": checkpoint["best_val"]
    }

    destination = output / f"{name}_best.pt"

    torch.save(lightweight, destination)

    size = destination.stat().st_size / 1024**2

    print(f"Saved {destination}: {size:.2f} MB")

