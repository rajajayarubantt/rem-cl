"""
Training script for Riemannian Equilibrium Propagation (REM-CL).

Implements four orthogonal method combinations:
    adamw        : AdamW baseline
    manifold     : Diagonal Fisher natural-gradient preconditioner
    ewc          : AdamW + Elastic Weight Consolidation penalty
    manifold_ewc : Fisher preconditioner + EWC penalty (recommended)

Usage:
    # Single task
    python scripts/train.py --dataset mnist --method manifold_ewc
    
    # Continual learning (CIFAR-100)
    python scripts/train.py --continual \
        --datasets cifar100_task0 cifar100_task1 cifar100_task2 cifar100_task3 cifar100_task4 \
        --method manifold_ewc --ewc-lambda 50000
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.model import EquilibriumClassifier
from src.manifold import DiagonalFisherPreconditioner, AdamW
from src.ewc import EWCRegularizer
from src.utils import set_seed, MetricsLogger, accuracy, get_device


# --------------------------------------------------------------------------- #
# Dataset Configuration Helpers
# --------------------------------------------------------------------------- #
def get_dataset_config(dataset_name: str) -> Tuple[int, int]:
    """
    Return (input_dim, num_classes) for a given dataset name.
    Extend this dict to add new datasets without touching CLI choices.
    """
    configs = {
        # MNIST variants (28x28 grayscale, 10 classes)
        "mnist": (784, 10),
        "fashion": (784, 10),
        "kmnist": (784, 10),
        
        # CIFAR-10 splits (32x32 RGB, 2 classes per task)
        **{f"cifar10_task{i}": (3072, 2) for i in range(5)},
        
        # CIFAR-100 splits (32x32 RGB, 20 classes per task)
        **{f"cifar100_task{i}": (3072, 20) for i in range(5)},
    }
    
    if dataset_name not in configs:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available: {list(configs.keys())}"
        )
    return configs[dataset_name]


# --------------------------------------------------------------------------- #
# Data Loading
# --------------------------------------------------------------------------- #
def load_dataset(name: str, split: str, data_dir: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load preprocessed dataset from .pt file."""
    path = data_dir / "processed" / f"{name}_{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run 'python scripts/prepare_data.py' first."
        )
    data = torch.load(path, map_location="cpu", weights_only=True)
    return data["x"], data["y"]


def make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = True) -> DataLoader:
    """Create DataLoader from tensors."""
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


# --------------------------------------------------------------------------- #
# Method Factory
# --------------------------------------------------------------------------- #
def build_method(model: torch.nn.Module, method: str, lr: float):
    """
    Build optimizer/manifold/EWC combination.
    
    Returns:
        opt: Optimizer instance (or None if using manifold)
        manifold: Preconditioner instance (or None)
        use_manifold: bool
        use_ewc: bool
    """
    if method == "adamw":
        return AdamW(model.parameters(), lr=lr), None, False, False
    elif method == "manifold":
        return None, DiagonalFisherPreconditioner(model.parameters()), True, False
    elif method == "ewc":
        return AdamW(model.parameters(), lr=lr), None, False, True
    elif method == "manifold_ewc":
        return None, DiagonalFisherPreconditioner(model.parameters()), True, True
    else:
        raise ValueError(f"Unknown method: {method}. Choose from: adamw, manifold, ewc, manifold_ewc")


# --------------------------------------------------------------------------- #
# Training Loop
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    opt: Optional[AdamW],
    manifold: Optional[DiagonalFisherPreconditioner],
    use_manifold: bool,
    use_ewc: bool,
    ewc: Optional[EWCRegularizer],
    lambda_ewc: float,
    lr: float,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch. Returns (avg_loss, avg_acc)."""
    model.train()
    total_loss = total_acc = 0.0
    n_batches = 0
    
    pbar = tqdm(loader, desc="  train", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)

        # Zero gradients
        if use_manifold:
            for p in model.parameters():
                p.grad = None
        else:
            opt.zero_grad(set_to_none=True)

        # Forward pass
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        
        # Add EWC penalty if applicable
        if use_ewc and ewc is not None:
            loss = loss + ewc.penalty(model, lambda_ewc)

        # Backward pass
        loss.backward()

        # Update step
        if use_manifold and manifold is not None:
            manifold.update(model.parameters())
            manifold.step(model.parameters(), lr=lr)
        elif opt is not None:
            opt.step()

        # Metrics
        total_loss += loss.item()
        total_acc += accuracy(logits, y)
        n_batches += 1
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{total_acc/n_batches:.4f}")
    
    return total_loss / n_batches, total_acc / n_batches


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    """Evaluate model. Returns (avg_loss, avg_acc)."""
    model.eval()
    total_loss = total_acc = 0.0
    n_batches = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y).item()
        total_acc += accuracy(logits, y)
        n_batches += 1
        
    return total_loss / n_batches, total_acc / n_batches


# --------------------------------------------------------------------------- #
# Experiment Modes
# --------------------------------------------------------------------------- #
def run_single(args: argparse.Namespace, device: torch.device, out_dir: Path, logger: MetricsLogger):
    """Run single-task training."""
    data_dir = PROJECT_ROOT / "data"
    x_tr, y_tr = load_dataset(args.dataset, "train", data_dir)
    x_te, y_te = load_dataset(args.dataset, "test", data_dir)
    
    train_loader = make_loader(x_tr, y_tr, args.batch_size, shuffle=True)
    test_loader = make_loader(x_te, y_te, args.batch_size, shuffle=False)

    input_dim, num_classes = get_dataset_config(args.dataset)
    model = EquilibriumClassifier(input_dim, args.hidden_dim, num_classes, args.fp_iters).to(device)
    print(f"Model config: input_dim={input_dim}, hidden_dim={args.hidden_dim}, num_classes={num_classes}")

    opt, manifold, use_manifold, use_ewc = build_method(model, args.method, args.lr)
    ewc = EWCRegularizer() if use_ewc else None

    if use_ewc:
        print("[WARN] EWC penalty is 0 in single-task mode (no past tasks). "
              "Use --continual for meaningful EWC evaluation.")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, opt, manifold, use_manifold, use_ewc, ewc, 
            args.ewc_lambda, args.lr, device
        )
        te_loss, te_acc = evaluate(model, test_loader, device)
        
        logger.log(
            epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
            test_loss=te_loss, test_acc=te_acc, time=time.time()-t0
        )
        print(f"Epoch {epoch:2d}/{args.epochs} | Train {tr_loss:.4f}/{tr_acc:.4f} "
              f"| Test {te_loss:.4f}/{te_acc:.4f} | {time.time()-t0:.1f}s")
              
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), out_dir / "checkpoints" / "best.pt")
            
    print(f"\n✓ Best test accuracy: {best_acc:.4f}")


def run_continual(args: argparse.Namespace, device: torch.device, out_dir: Path, logger: MetricsLogger):
    """Run continual learning across multiple sequential tasks."""
    data_dir = PROJECT_ROOT / "data"
    datasets: Dict[str, Dict[str, DataLoader]] = {}
    
    # Load all tasks
    for name in args.datasets:
        x_tr, y_tr = load_dataset(name, "train", data_dir)
        x_te, y_te = load_dataset(name, "test", data_dir)
        datasets[name] = {
            "train": make_loader(x_tr, y_tr, args.batch_size, shuffle=True),
            "test":  make_loader(x_te, y_te, args.batch_size, shuffle=False),
        }
    
    # Initialize model based on first task config
    input_dim, num_classes = get_dataset_config(args.datasets[0])
    model = EquilibriumClassifier(input_dim, args.hidden_dim, num_classes, args.fp_iters).to(device)
    print(f"Model config: input_dim={input_dim}, hidden_dim={args.hidden_dim}, num_classes={num_classes}")

    opt, manifold, use_manifold, use_ewc = build_method(model, args.method, args.lr)
    ewc = EWCRegularizer() if use_ewc else None

    results: Dict[str, Dict[str, float]] = {}
    
    for i, ds_name in enumerate(args.datasets):
        print(f"\n{'='*60}\nPhase {i+1}/{len(args.datasets)}: Training on {ds_name.upper()}\n{'='*60}")
        loader = datasets[ds_name]["train"]

        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_acc = train_one_epoch(
                model, loader, opt, manifold, use_manifold, use_ewc, ewc,
                args.ewc_lambda, args.lr, device
            )
            
            # Evaluate on ALL tasks to measure forgetting
            accs = {ev: evaluate(model, d["test"], device)[1] 
                    for ev, d in datasets.items()}
            
            logger.log(
                epoch=epoch + i * args.epochs, phase=ds_name,
                train_loss=tr_loss, train_acc=tr_acc,
                **{f"acc_{k}": v for k, v in accs.items()}
            )
            print(f"  ep {epoch:2d} | train {tr_acc:.4f} | " + 
                  " | ".join(f"{k}:{v:.4f}" for k, v in accs.items()))

        # Snapshot EWC after completing this task
        if use_ewc and ewc is not None:
            ewc.snapshot(model, loader, device, n_batches=args.ewc_fisher_batches)

        results[ds_name] = accs

    # Forgetting analysis
    print(f"\n{'='*60}\nFORGETTING ANALYSIS\n{'='*60}")
    for i in range(1, len(args.datasets)):
        prev_ds = args.datasets[i-1]
        curr_ds = args.datasets[i]
        retained_acc = results[curr_ds].get(prev_ds, 0.0)
        print(f"After {curr_ds.upper()}, accuracy on {prev_ds.upper()}: {retained_acc:.4f}")
        
    print(f"\n✓ Results saved to: {out_dir}")


# --------------------------------------------------------------------------- #
# CLI & Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="REM-CL Training Script")
    
    # Dataset selection
    p.add_argument("--dataset", default="mnist", type=str, help="Single dataset name")
    p.add_argument("--continual", action="store_true", help="Enable continual learning mode")
    p.add_argument("--datasets", nargs="+", default=None, 
                   help="List of datasets for continual learning (overrides --dataset)")
    
    # Hyperparameters
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default 1e-3 for CIFAR)")
    p.add_argument("--hidden-dim", type=int, default=1024)
    p.add_argument("--fp-iters", type=int, default=50, help="Fixed-point iterations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="outputs", type=str)
    
    # Method selection
    p.add_argument("--method", default="manifold_ewc",
                   choices=["adamw", "manifold", "ewc", "manifold_ewc"],
                   help="Training method")
    
    # EWC specific
    p.add_argument("--ewc-lambda", type=float, default=2000.0,
                   help="EWC penalty strength (try 2000 for MNIST, 50000 for CIFAR)")
    p.add_argument("--ewc-fisher-batches", type=int, default=100,
                   help="Batches to estimate Fisher Information per task")
                   
    return p.parse_args()


def main():
    args = parse_args()
    
    # Set defaults for continual mode
    if args.continual and args.datasets is None:
        args.datasets = ["cifar100_task0", "cifar100_task1", "cifar100_task2", 
                         "cifar100_task3", "cifar100_task4"]
    elif not args.continual:
        args.datasets = [args.dataset]  # Normalize to list for consistency
        
    set_seed(args.seed)
    device = get_device()
    
    # Build experiment name
    tag = args.method
    if args.method in ("ewc", "manifold_ewc"):
        tag += f"_lam{int(args.ewc_lambda)}"
        
    prefix = "continual" if args.continual else args.dataset
    exp_name = f"{prefix}_{'_'.join(args.datasets)}_{tag}_seed{args.seed}"
    
    out_dir = PROJECT_ROOT / args.output_dir / exp_name
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(out_dir / "train_log.json")

    print(f"\n{'='*60}")
    print(f"Experiment: {exp_name}")
    print(f"Method: {args.method} | LR: {args.lr} | Seed: {args.seed}")
    if args.method in ("ewc", "manifold_ewc"):
        print(f"EWC Lambda: {args.ewc_lambda}")
    print(f"Output: {out_dir}")
    print(f"{'='*60}\n")

    if args.continual:
        run_continual(args, device, out_dir, logger)
    else:
        run_single(args, device, out_dir, logger)


if __name__ == "__main__":
    main()