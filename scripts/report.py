"""
Generate visual report from training logs.

Creates:
- Loss curves (train/test)
- Accuracy curves
- Continual learning forgetting plot
- Comparison between manifold vs AdamW
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Windows
import matplotlib.pyplot as plt
import numpy as np


def load_all_logs(outputs_dir: Path) -> Dict[str, Dict]:
    """Load all experiment logs from outputs directory."""
    logs = {}
    if not outputs_dir.exists():
        print(f"No outputs directory found at {outputs_dir}")
        return logs
    
    for exp_dir in outputs_dir.iterdir():
        if exp_dir.is_dir():
            log_file = exp_dir / "train_log.json"
            if log_file.exists():
                with open(log_file, "r") as f:
                    logs[exp_dir.name] = json.load(f)
                print(f"Loaded: {exp_dir.name}")
    
    return logs


def plot_single_experiment(log: Dict, title: str, save_path: Path):
    """Plot loss and accuracy for a single experiment."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = log["epoch"]
    
    # Loss plot
    ax = axes[0]
    ax.plot(epochs, log["train_loss"], label="Train", linewidth=2)
    ax.plot(epochs, log["test_loss"], label="Test", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{title} - Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax = axes[1]
    ax.plot(epochs, log["train_acc"], label="Train", linewidth=2)
    ax.plot(epochs, log["test_acc"], label="Test", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title} - Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_continual_learning(logs: Dict, save_path: Path):
    """Plot continual learning results across multiple experiments."""
    # Group logs by method
    manifold_logs = {k: v for k, v in logs.items() if "manifold" in k}
    adamw_logs = {k: v for k, v in logs.items() if "adamw" in k}
    
    if not manifold_logs and not adamw_logs:
        print("No continual learning logs found. Run with --continual flag.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy on each dataset over time
    all_datasets = set()
    for log in logs.values():
        for key in log.keys():
            if key.startswith("acc_"):
                all_datasets.add(key.replace("acc_", ""))
    
    colors = {"mnist": "#1f77b4", "fashion": "#ff7f0e"}
    
    # Manifold results
    ax = axes[0]
    for name, log in manifold_logs.items():
        epochs = log["epoch"]
        for ds in all_datasets:
            key = f"acc_{ds}"
            if key in log:
                ax.plot(epochs, log[key], label=f"{ds.upper()}", 
                       color=colors.get(ds, None), linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Diagonal Fisher Manifold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # AdamW results
    ax = axes[1]
    for name, log in adamw_logs.items():
        epochs = log["epoch"]
        for ds in all_datasets:
            key = f"acc_{ds}"
            if key in log:
                ax.plot(epochs, log[key], label=f"{ds.upper()}",
                       color=colors.get(ds, None), linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("AdamW Baseline")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.suptitle("Continual Learning: Accuracy Over Time", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_comparison(logs: Dict, save_path: Path):
    """Compare manifold vs AdamW on same dataset."""
    # Group by dataset
    by_dataset = {}
    for name, log in logs.items():
        if "continual" in name:
            continue
        ds = name.split("_")[0]
        method = "manifold" if "manifold" in name else "adamw"
        if ds not in by_dataset:
            by_dataset[ds] = {}
        by_dataset[ds][method] = log
    
    if not by_dataset:
        print("No single-dataset experiments found for comparison.")
        return
    
    fig, axes = plt.subplots(len(by_dataset), 2, figsize=(14, 5 * len(by_dataset)))
    if len(by_dataset) == 1:
        axes = axes.reshape(1, -1)
    
    for i, (ds, methods) in enumerate(by_dataset.items()):
        # Loss comparison
        ax = axes[i, 0]
        for method, log in methods.items():
            ax.plot(log["epoch"], log["test_loss"], label=method, linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test Loss")
        ax.set_title(f"{ds.upper()} - Test Loss Comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Accuracy comparison
        ax = axes[i, 1]
        for method, log in methods.items():
            ax.plot(log["epoch"], log["test_acc"], label=method, linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test Accuracy")
        ax.set_title(f"{ds.upper()} - Test Accuracy Comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def print_summary(logs: Dict):
    """Print a summary table of all experiments."""
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    print(f"{'Experiment':<40} {'Best Test Acc':<15} {'Final Loss':<15}")
    print("-"*70)
    
    for name, log in sorted(logs.items()):
        if "test_acc" in log:
            best_acc = max(log["test_acc"])
            final_loss = log["test_loss"][-1]
            print(f"{name:<40} {best_acc:<15.4f} {final_loss:<15.4f}")
    
    print("="*70)


def main():
    outputs_dir = PROJECT_ROOT / "outputs"
    figures_dir = outputs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading logs from: {outputs_dir}\n")
    logs = load_all_logs(outputs_dir)
    
    if not logs:
        print("\nNo logs found. Run training first:")
        print("  python scripts/train.py --dataset mnist --use-manifold")
        print("  python scripts/train.py --dataset mnist --no-manifold")
        return
    
    # Print summary
    print_summary(logs)
    
    # Plot each single experiment
    for name, log in logs.items():
        if "continual" not in name:
            plot_single_experiment(
                log, name, figures_dir / f"{name}_curves.png"
            )
    
    # Plot continual learning comparison
    plot_continual_learning(logs, figures_dir / "continual_learning.png")
    
    # Plot method comparison
    plot_comparison(logs, figures_dir / "method_comparison.png")
    
    print(f"\nAll figures saved to: {figures_dir}")
    print("Done!")


if __name__ == "__main__":
    main()