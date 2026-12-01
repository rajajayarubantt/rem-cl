"""Utility functions: seeding, logging, metrics."""
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class MetricsLogger:
    """Logs training metrics to JSON file."""
    
    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics: Dict[str, list] = {}
    
    def log(self, epoch: int, **kwargs):
        """Log metrics for an epoch."""
        if "epoch" not in self.metrics:
            self.metrics["epoch"] = []
        self.metrics["epoch"].append(epoch)
        for k, v in kwargs.items():
            if k not in self.metrics:
                self.metrics[k] = []
            if isinstance(v, (int, float, str, bool)) or v is None:
                self.metrics[k].append(v)
            else:
                # tensors, numpy scalars, etc.
                try:
                    self.metrics[k].append(float(v))
                except (TypeError, ValueError):
                    self.metrics[k].append(str(v))
        self._save()
    
    def _save(self):
        with open(self.log_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
    
    @classmethod
    def load(cls, log_path: Path) -> Dict[str, list]:
        with open(log_path, "r") as f:
            return json.load(f)


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    """Compute top-1 accuracy."""
    pred = output.argmax(dim=1)
    return (pred == target).float().mean().item()


def get_device() -> torch.device:
    """Get best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device("cpu")
        print("Using CPU (slow!)")
    return device