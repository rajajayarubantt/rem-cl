"""
Main training script for Equilibrium Propagation on Learned Manifolds.

Supports:
- Single dataset training (MNIST, FashionMNIST)
- Continual learning (train on MNIST, then FashionMNIST)
- Baseline comparison (AdamW vs Diagonal Fisher)
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.model import EquilibriumClassifier
from src.manifold import DiagonalFisherPreconditioner, AdamW
from src.utils import set_seed, MetricsLogger, accuracy, get_device


def load_dataset(name: str, split: str, data_dir: Path):
    """Load preprocessed dataset."""
    path = data_dir / "processed" / f"{name}_{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run scripts/prepare_data.py first."
        )
    data = torch.load(path, map_location="cpu")
    return data["x"], data["y"]


def make_loader(x, y, batch_size, shuffle=True):
    """Create a DataLoader from tensors."""
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model, loader, optimizer, manifold, device, use_manifold):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        
        # Forward
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        
        # Backward
        optimizer.zero_grad() if not use_manifold else None
        if use_manifold:
            # Manual zero_grad for manifold
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None
        loss.backward()
        
        # Update
        if use_manifold:
            manifold.update(model.parameters())
            manifold.step(model.parameters(), lr=optimizer.lr)
        else:
            optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        total_acc += accuracy(logits, y)
        n_batches += 1
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{total_acc/n_batches:.4f}")
    
    return total_loss / n_batches, total_acc / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item()
        total_acc += accuracy(logits, y)
        n_batches += 1
    
    return total_loss / n_batches, total_acc / n_batches


def parse_args():
    parser = argparse.ArgumentParser(description="Train Equilibrium Manifold model")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion"])
    parser.add_argument("--continual", action="store_true", help="Run continual learning experiment")
    parser.add_argument("--datasets", nargs="+", default=["mnist", "fashion"], help="Datasets for continual learning")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--fp-iters", type=int, default=50, help="Fixed-point iterations")
    parser.add_argument("--use-manifold", action="store_true", help="Use Fisher manifold preconditioner")
    parser.add_argument("--no-manifold", action="store_true", help="Use AdamW baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    
    # Output directory with experiment name
    method = "manifold" if args.use_manifold else "adamw"
    exp_name = f"{args.dataset}_{method}_seed{args.seed}"
    if args.continual:
        exp_name = f"continual_{'_'.join(args.datasets)}_{method}_seed{args.seed}"
    
    out_dir = PROJECT_ROOT / args.output_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    
    logger = MetricsLogger(out_dir / "train_log.json")
    
    print(f"\n{'='*60}")
    print(f"Experiment: {exp_name}")
    print(f"Method: {'Diagonal Fisher Manifold' if args.use_manifold else 'AdamW baseline'}")
    print(f"Output: {out_dir}")
    print(f"{'='*60}\n")
    
    if args.continual:
        run_continual(args, device, out_dir, logger)
    else:
        run_single(args, device, out_dir, logger)


def run_single(args, device, out_dir, logger):
    """Train on a single dataset."""
    data_dir = PROJECT_ROOT / "data"
    
    # Load data
    x_train, y_train = load_dataset(args.dataset, "train", data_dir)
    x_test, y_test = load_dataset(args.dataset, "test", data_dir)
    
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True)
    test_loader = make_loader(x_test, y_test, args.batch_size, shuffle=False)
    
    # Model
    model = EquilibriumClassifier(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        num_classes=10,
        fp_iters=args.fp_iters,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    if args.use_manifold:
        optimizer = type('Opt', (), {'lr': args.lr})()  # Dummy for manifold
        manifold = DiagonalFisherPreconditioner(model.parameters(), decay=0.95)
    else:
        optimizer = AdamW(model.parameters(), lr=args.lr)
        manifold = None
    
    # Training loop
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, manifold, device, args.use_manifold
        )
        test_loss, test_acc = evaluate(model, test_loader, device)
        dt = time.time() - t0
        
        logger.log(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_loss=test_loss,
            test_acc=test_acc,
            time=dt,
        )
        
        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"Train: {train_loss:.4f} / {train_acc:.4f} | "
            f"Test: {test_loss:.4f} / {test_acc:.4f} | "
            f"{dt:.1f}s"
        )
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out_dir / "checkpoints" / "best.pt")
    
    print(f"\nBest test accuracy: {best_acc:.4f}")
    print(f"Results saved to: {out_dir}")


def run_continual(args, device, out_dir, logger):
    """Continual learning: train on dataset 1, then dataset 2, measure forgetting."""
    data_dir = PROJECT_ROOT / "data"
    
    # Load all datasets
    datasets = {}
    for name in args.datasets:
        x_tr, y_tr = load_dataset(name, "train", data_dir)
        x_te, y_te = load_dataset(name, "test", data_dir)
        datasets[name] = {
            "train": make_loader(x_tr, y_tr, args.batch_size, shuffle=True),
            "test": make_loader(x_te, y_te, args.batch_size, shuffle=False),
        }
    
    # Model
    model = EquilibriumClassifier(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        num_classes=10,
        fp_iters=args.fp_iters,
    ).to(device)
    
    # Optimizer
    if args.use_manifold:
        optimizer = type('Opt', (), {'lr': args.lr})()
        manifold = DiagonalFisherPreconditioner(model.parameters(), decay=0.95)
    else:
        optimizer = AdamW(model.parameters(), lr=args.lr)
        manifold = None
    
    # Train sequentially on each dataset
    results = {}
    for i, ds_name in enumerate(args.datasets):
        print(f"\n{'='*60}")
        print(f"Phase {i+1}: Training on {ds_name.upper()}")
        print(f"{'='*60}")
        
        loader = datasets[ds_name]["train"]
        
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, loader, optimizer, manifold, device, args.use_manifold
            )
            
            # Evaluate on ALL datasets to measure forgetting
            accs = {}
            for eval_name, eval_data in datasets.items():
                _, eval_acc = evaluate(model, eval_data["test"], device)
                accs[eval_name] = eval_acc
            
            logger.log(
                epoch=epoch + i * args.epochs,
                phase=ds_name,
                train_loss=train_loss,
                train_acc=train_acc,
                **{f"acc_{k}": v for k, v in accs.items()},
            )
            
            print(
                f"  Epoch {epoch:2d} | Train: {train_acc:.4f} | "
                + " | ".join(f"{k}: {v:.4f}" for k, v in accs.items())
            )
        
        results[ds_name] = accs
    
    # Compute forgetting
    print(f"\n{'='*60}")
    print("FORGETTING ANALYSIS")
    print(f"{'='*60}")
    for i in range(1, len(args.datasets)):
        prev = args.datasets[i-1]
        curr = args.datasets[i]
        # Accuracy on prev dataset after training on prev vs after training on curr
        # (approximated by final acc on prev)
        final_acc = results[curr].get(prev, 0.0)
        print(f"After training on {curr}, accuracy on {prev}: {final_acc:.4f}")
    
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()