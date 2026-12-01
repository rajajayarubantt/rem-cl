"""Prepare all datasets: MNIST, Fashion, KMNIST, CIFAR-10, CIFAR-100."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torchvision
from torchvision import transforms


def prepare_mnist_variant(name: str, data_dir: Path, out_dir: Path):
    """Prepare MNIST, FashionMNIST, or KMNIST (28x28 grayscale, 10 classes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_cls = {
        "mnist": torchvision.datasets.MNIST,
        "fashion": torchvision.datasets.FashionMNIST,
        "kmnist": torchvision.datasets.KMNIST,
    }[name]
    
    print(f"Preparing {name.upper()}...")
    
    # Load raw data
    train_ds = dataset_cls(root=data_dir, train=True, download=False)
    test_ds = dataset_cls(root=data_dir, train=False, download=False)
    
    # Convert to float, flatten, and normalize manually
    train_x = train_ds.data.float().view(-1, 784) / 255.0
    train_x = (train_x - 0.1307) / 0.3081
    train_y = train_ds.targets.long()
    
    test_x = test_ds.data.float().view(-1, 784) / 255.0
    test_x = (test_x - 0.1307) / 0.3081
    test_y = test_ds.targets.long()
    
    torch.save({"x": train_x, "y": train_y}, out_dir / f"{name}_train.pt")
    torch.save({"x": test_x, "y": test_y}, out_dir / f"{name}_test.pt")
    print(f"  Train: {train_x.shape}, Test: {test_x.shape}")


def prepare_cifar_split(name: str, num_tasks: int, classes_per_task: int, 
                        data_dir: Path, out_dir: Path):
    """Split CIFAR-10 or CIFAR-100 into sequential tasks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    
    dataset_cls = torchvision.datasets.CIFAR100 if name == "cifar100" else torchvision.datasets.CIFAR10
    
    print(f"Preparing {name.upper()} split into {num_tasks} tasks...")
    
    train_ds = dataset_cls(root=data_dir, train=True, download=False)
    test_ds = dataset_cls(root=data_dir, train=False, download=False)
    
    train_x = torch.tensor(train_ds.data).permute(0, 3, 1, 2).float() / 255.0
    train_y = torch.tensor(train_ds.targets).long()
    test_x = torch.tensor(test_ds.data).permute(0, 3, 1, 2).float() / 255.0
    test_y = torch.tensor(test_ds.targets).long()
    
    for c in range(3):
        train_x[:, c] = (train_x[:, c] - mean[c]) / std[c]
        test_x[:, c] = (test_x[:, c] - mean[c]) / std[c]
    
    train_x = train_x.reshape(train_x.size(0), -1)
    test_x = test_x.reshape(test_x.size(0), -1)
    
    for task_id in range(num_tasks):
        start_class = task_id * classes_per_task
        end_class = start_class + classes_per_task
        
        train_mask = (train_y >= start_class) & (train_y < end_class)
        test_mask = (test_y >= start_class) & (test_y < end_class)
        
        train_data = {"x": train_x[train_mask], "y": train_y[train_mask] - start_class}
        test_data = {"x": test_x[test_mask], "y": test_y[test_mask] - start_class}
        
        torch.save(train_data, out_dir / f"{name}_task{task_id}_train.pt")
        torch.save(test_data, out_dir / f"{name}_task{task_id}_test.pt")
        print(f"  Task {task_id}: Train {train_data['x'].shape[0]}, Test {test_data['x'].shape[0]}")


if __name__ == "__main__":
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    
    for name in ["mnist", "fashion", "kmnist"]:
        prepare_mnist_variant(name, raw_dir, proc_dir)
    
    prepare_cifar_split("cifar100", num_tasks=5, classes_per_task=20, data_dir=raw_dir, out_dir=proc_dir)
    prepare_cifar_split("cifar10", num_tasks=5, classes_per_task=2, data_dir=raw_dir, out_dir=proc_dir)
    
    print("\nAll datasets prepared!")