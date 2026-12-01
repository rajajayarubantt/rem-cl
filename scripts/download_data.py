"""Download MNIST and FashionMNIST datasets."""
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torchvision
from torchvision import transforms


def download_datasets(data_dir: Path):
    """Download MNIST and FashionMNIST to data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Downloading MNIST...")
    torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    torchvision.datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    print("Downloading FashionMNIST...")
    torchvision.datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    torchvision.datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    print(f"\nDatasets downloaded to: {data_dir}")


if __name__ == "__main__":
    data_dir = PROJECT_ROOT / "data" / "raw"
    download_datasets(data_dir)