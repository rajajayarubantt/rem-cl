"""Prepare datasets: flatten, normalize, cache as .pt files for fast loading."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torchvision
from torchvision import transforms


def prepare_dataset(name: str, data_dir: Path, out_dir: Path):
    """Load, flatten, and save dataset as .pt files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten 28x28 -> 784
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    dataset_cls = {
        "mnist": torchvision.datasets.MNIST,
        "fashion": torchvision.datasets.FashionMNIST,
    }[name]
    
    print(f"Preparing {name.upper()}...")
    
    train_ds = dataset_cls(root=data_dir, train=True, transform=transform)
    test_ds = dataset_cls(root=data_dir, train=False, transform=transform)
    
    # Cache as tensors for fast loading
    train_data = {
        "x": train_ds.data.float().view(-1, 784) / 255.0,
        "y": train_ds.targets.long(),
    }
    # Apply normalization
    train_data["x"] = (train_data["x"] - 0.1307) / 0.3081
    
    test_data = {
        "x": test_ds.data.float().view(-1, 784) / 255.0,
        "y": test_ds.targets.long(),
    }
    test_data["x"] = (test_data["x"] - 0.1307) / 0.3081
    
    torch.save(train_data, out_dir / f"{name}_train.pt")
    torch.save(test_data, out_dir / f"{name}_test.pt")
    
    print(f"  Train: {train_data['x'].shape}, Test: {test_data['x'].shape}")
    print(f"  Saved to: {out_dir}")


if __name__ == "__main__":
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    
    for name in ["mnist", "fashion"]:
        prepare_dataset(name, raw_dir, proc_dir)
    
    print("\nAll datasets prepared!")