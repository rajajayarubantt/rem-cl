"""
Visual report generator for Equilibrium Manifold experiments.

Generates:
- Single-task loss/accuracy curves (smoothed)
- Continual learning accuracy over time (2x2 grid for 4 methods)
- Catastrophic forgetting curves with multi-seed averaging (Mean ± Std)
- Lambda sweep trade-off curve (MNIST/Fashion stability vs plasticity)
- CIFAR-100 lambda sweep (retention vs lambda)
- Method comparison plots
- Standard CL metrics: AIA, FM, BWT

Usage:
    python scripts/report.py
"""
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
METHOD_ORDER = ["adamw", "manifold", "ewc", "manifold_ewc"]
METHOD_LABEL = {
    "adamw": "AdamW",
    "manifold": "Manifold",
    "ewc": "EWC",
    "manifold_ewc": "Manifold+EWC",
}
TASK_COLORS = {
    "mnist": "#1f77b4",
    "fashion": "#ff7f0e",
    "kmnist": "#2ca02c",
    "cifar100_task0": "#d62728",
    "cifar100_task1": "#9467bd",
    "cifar100_task2": "#8c564b",
    "cifar100_task3": "#e377c2",
    "cifar100_task4": "#7f7f7f",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def smooth_data(data, window=3):
    """Trailing moving average to reduce epoch-to-epoch noise."""
    if len(data) < window:
        return data
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        window_vals = data[start:i+1]
        smoothed.append(sum(window_vals) / len(window_vals))
    return smoothed


def method_of(name: str) -> str:
    """Extract method name from experiment folder name."""
    if "manifold_ewc" in name: return "manifold_ewc"
    if "ewc" in name:          return "ewc"
    if "manifold" in name:     return "manifold"
    return "adamw"


def extract_lambda(name: str) -> Optional[float]:
    """Extract lambda value from experiment name (e.g., 'lam1000' -> 1000.0)."""
    m = re.search(r"lam(\d+)", name)
    return float(m.group(1)) if m else None


def extract_seed(name: str) -> Optional[int]:
    """Extract seed value from experiment name."""
    m = re.search(r"seed(\d+)", name)
    return int(m.group(1)) if m else None


def get_base_name(name: str) -> str:
    """Remove seed to group experiments."""
    base = re.sub(r"_seed\d+", "", name)
    return base


def extract_tasks(name: str) -> List[str]:
    """Extract task names from experiment folder name."""
    matches = re.findall(r'(mnist|fashion|kmnist|cifar100_task\d|cifar10_task\d|svhn|emnist)', name.lower())
    seen = set()
    tasks = []
    for m in matches:
        if m not in seen:
            tasks.append(m)
            seen.add(m)
    return tasks


def load_all_logs(outputs_dir: Path) -> Dict[str, Dict]:
    """Load all experiment logs from outputs directory."""
    logs = {}
    if not outputs_dir.exists():
        print(f"No outputs dir at {outputs_dir}")
        return logs
    for exp_dir in outputs_dir.iterdir():
        if exp_dir.is_dir():
            f = exp_dir / "train_log.json"
            if f.exists():
                logs[exp_dir.name] = json.load(open(f))
                print(f"Loaded: {exp_dir.name}")
    return logs


# --------------------------------------------------------------------------- #
# Continual Learning Metrics
# --------------------------------------------------------------------------- #
def compute_cl_metrics(log: Dict, tasks: List[str]) -> Dict[str, float]:
    """
    Compute standard continual learning metrics from a log.
    
    Returns:
        - AIA: Average Incremental Accuracy
        - FM:  Forgetting Measure (max drop across tasks)
        - BWT: Backward Transfer (avg change on old tasks after new ones)
    """
    if not tasks:
        return {}
    
    phases = log.get("phase", [])
    if not phases:
        return {}
    
    unique_phases = []
    for p in phases:
        if p not in unique_phases:
            unique_phases.append(p)
    
    n_phases = len(unique_phases)
    acc_matrix = np.zeros((n_phases, len(tasks)))
    
    for i, phase in enumerate(unique_phases):
        phase_epochs = [e for e, p in zip(log["epoch"], phases) if p == phase]
        if not phase_epochs:
            continue
        last_epoch = max(phase_epochs)
        idx = log["epoch"].index(last_epoch)
        
        for j, task in enumerate(tasks):
            key = f"acc_{task}"
            if key in log and idx < len(log[key]):
                acc_matrix[i][j] = log[key][idx]
    
    aia = acc_matrix.mean()
    
    forgetting = []
    for j, task in enumerate(tasks):
        task_phase = tasks.index(task) if task in tasks else 0
        if task_phase < n_phases - 1:
            peak = acc_matrix[task_phase][j]
            min_after = acc_matrix[task_phase+1:, j].min() if task_phase+1 < n_phases else peak
            forgetting.append(peak - min_after)
    fm = max(forgetting) if forgetting else 0.0
    
    bwt_values = []
    for j in range(len(tasks)):
        if j < n_phases - 1:
            initial = acc_matrix[j][j]
            final = acc_matrix[-1][j]
            bwt_values.append(final - initial)
    bwt = np.mean(bwt_values) if bwt_values else 0.0
    
    return {"AIA": aia, "FM": fm, "BWT": bwt, "acc_matrix": acc_matrix}


# --------------------------------------------------------------------------- #
# Plotting Functions
# --------------------------------------------------------------------------- #
def plot_single(log: Dict, title: str, path: Path):
    """Plot loss and accuracy for a single-task experiment (smoothed)."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    e = log["epoch"]
    
    train_loss_smooth = smooth_data(log["train_loss"], window=3)
    test_loss_smooth = smooth_data(log["test_loss"], window=3)
    train_acc_smooth = smooth_data(log["train_acc"], window=3)
    test_acc_smooth = smooth_data(log["test_acc"], window=3)
    
    ax[0].plot(e, train_loss_smooth, label="Train", lw=2)
    ax[0].plot(e, test_loss_smooth, label="Test", lw=2)
    ax[0].set(xlabel="Epoch", ylabel="Loss", title=f"{title} - Loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    
    ax[1].plot(e, train_acc_smooth, label="Train", lw=2)
    ax[1].plot(e, test_acc_smooth, label="Test", lw=2)
    ax[1].set(xlabel="Epoch", ylabel="Acc", title=f"{title} - Acc", ylim=(0, 1.05))
    ax[1].legend(); ax[1].grid(alpha=.3)
    
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_continual(logs: Dict[str, Dict], path: Path):
    """Plot continual learning accuracy over time for all methods (2x2 grid)."""
    cont = {k: v for k, v in logs.items() if "continual" in k and "lam" not in k}
    if not cont:
        print("No continual logs (excluding lambda sweep).")
        return
    
    by_method = {}
    for k, v in cont.items():
        by_method.setdefault(method_of(k), []).append((k, v))
    
    methods = [m for m in METHOD_ORDER if m in by_method]
    n = len(methods)
    if n == 0:
        return
    
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 5*rows), squeeze=False)
    
    ds_set = set()
    for _, log in cont.items():
        for key in log:
            if key.startswith("acc_"):
                ds_set.add(key.replace("acc_", ""))
    
    for idx, m in enumerate(methods):
        ax = axes[idx // cols][idx % cols]
        for _, log in by_method[m]:
            for ds in ds_set:
                if f"acc_{ds}" in log:
                    ax.plot(log["epoch"], log[f"acc_{ds}"], label=ds.upper(),
                            color=TASK_COLORS.get(ds), lw=2)
        ax.set(xlabel="Epoch", ylabel="Accuracy",
               title=METHOD_LABEL.get(m, m), ylim=(0, 1.05))
        ax.legend(); ax.grid(alpha=.3)
    
    for j in range(n, rows*cols):
        axes[j//cols][j%cols].axis("off")
    
    plt.suptitle("Continual Learning: Accuracy Over Time", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_continual_multi_seed(logs: Dict[str, Dict], path: Path, dataset_filter: str, title_suffix: str):
    """Plot retention of the TRUE first task (from phase list) with multi-seed averaging."""
    cont = {k: v for k, v in logs.items() if "continual" in k and dataset_filter in k}
    if not cont:
        return

    groups = {}
    for name, log in cont.items():
        base = get_base_name(name)
        groups.setdefault(base, []).append(log)

    fig, ax = plt.subplots(figsize=(11, 6))
    first_task_label = None

    for base_name, group_logs in groups.items():
        method = method_of(base_name)
        lam = extract_lambda(base_name)

        max_epochs = max(len(l["epoch"]) for l in group_logs)
        epochs = list(range(1, max_epochs + 1))

        phases = group_logs[0].get("phase", [])
        if not phases:
            continue
        first_task = phases[0]
        first_task_label = first_task
        key = f"acc_{first_task}"

        task_accs = []
        for log in group_logs:
            if key in log:
                accs = list(log[key])
                accs = accs + [accs[-1]] * (max_epochs - len(accs))
                task_accs.append(accs)

        if not task_accs:
            continue

        acc_array = np.array(task_accs)
        mean_acc = np.array(smooth_data(np.mean(acc_array, axis=0), window=3))
        std_acc  = np.array(smooth_data(np.std(acc_array, axis=0),  window=3))
        epochs_arr = np.array(epochs)

        label = METHOD_LABEL.get(method, method)
        if lam:
            label += f" ($\\lambda={int(lam)}$)"

        ax.plot(epochs_arr, mean_acc, label=label, linewidth=2)
        ax.fill_between(epochs_arr, mean_acc - std_acc, mean_acc + std_acc, alpha=0.2)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(f"Accuracy on First Task ({first_task_label})", fontsize=12)
    ax.set_title(f"Catastrophic Forgetting Curve: Retention of Task 0 — {title_suffix}", fontsize=13)
    ax.legend(fontsize=9, loc='center right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_lambda_sweep(logs: Dict[str, Dict], path: Path):
    """Plot the stability-plasticity trade-off curve for MNIST/Fashion lambda sweep."""
    sweep = {k: v for k, v in logs.items() 
             if "continual" in k and "lam" in k and "manifold_ewc" in k and "mnist_fashion" in k}
    if not sweep:
        print("No MNIST/Fashion lambda sweep logs found.")
        return
    
    data = []
    for name, log in sweep.items():
        lam = extract_lambda(name)
        if lam is None:
            continue
        
        phases = log.get("phase", [])
        if not phases:
            continue
        
        fashion_epochs = [i for i, p in enumerate(phases) if p == "fashion"]
        if not fashion_epochs:
            continue
        last_idx = fashion_epochs[-1]
        
        mnist_acc = log.get("acc_mnist", [0])[last_idx] if "acc_mnist" in log else 0
        fashion_acc = log.get("acc_fashion", [0])[last_idx] if "acc_fashion" in log else 0
        avg_acc = (mnist_acc + fashion_acc) / 2
        
        data.append((lam, mnist_acc, fashion_acc, avg_acc))
    
    if not data:
        print("Could not extract MNIST/Fashion lambda sweep data.")
        return
    
    data.sort(key=lambda x: x[0])
    lambdas = [d[0] for d in data]
    mnist_accs = [d[1] for d in data]
    fashion_accs = [d[2] for d in data]
    avg_accs = [d[3] for d in data]
    
    best_idx = avg_accs.index(max(avg_accs))
    best_lam = lambdas[best_idx]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lambdas, mnist_accs, 'o-', label='MNIST (retained)', 
            linewidth=2, markersize=8, color='#1f77b4')
    ax.plot(lambdas, fashion_accs, 's-', label='Fashion (new)', 
            linewidth=2, markersize=8, color='#ff7f0e')
    ax.plot(lambdas, avg_accs, '^-', label='Average', 
            linewidth=3, markersize=10, color='red')
    
    ax.axvline(x=best_lam, color='gray', linestyle='--', alpha=0.5,
               label=f'$\\lambda={best_lam:.0f}$ (optimal)')
    ax.plot(best_lam, avg_accs[best_idx], 'r*', markersize=15, zorder=5)
    
    ax.set_xscale('log')
    ax.set_xlabel('$\\lambda$ (EWC penalty strength)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Stability-Plasticity Trade-off: Manifold + EWC (MNIST→Fashion)', fontsize=14)
    ax.legend(fontsize=11, loc='center right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    ax.text(0.02, 0.98, 
            f'Best $\\lambda={best_lam:.0f}$\nAvg Acc={avg_accs[best_idx]:.3f}',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_lambda_sweep_cifar(logs: Dict[str, Dict], path: Path):
    """Plot the Forgetting Measure vs Lambda for CIFAR-100."""
    sweep = {k: v for k, v in logs.items() if "continual" in k and "cifar100" in k and "lam" in k}
    if not sweep:
        return
    
    data = []
    for name, log in sweep.items():
        lam = extract_lambda(name)
        if lam is None:
            continue
        
        phases = log.get("phase", [])
        if not phases:
            continue
        
        task0_key = "acc_cifar100_task0"
        if task0_key in log:
            final_acc = log[task0_key][-1]
            data.append((lam, final_acc))
            
    if not data:
        return
    
    data.sort(key=lambda x: x[0])
    lambdas = [d[0] for d in data]
    accs = [d[1] for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lambdas, accs, 'o-', linewidth=2, markersize=8, color='#1f77b4')
    ax.set_xscale('log')
    ax.set_xlabel('$\\lambda$ (EWC penalty strength)', fontsize=12)
    ax.set_ylabel('Final Accuracy on Task 0 (Retention)', fontsize=12)
    ax.set_title('CIFAR-100: Effect of Lambda on Catastrophic Forgetting', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_method_comparison(logs: Dict[str, Dict], path: Path):
    """Compare methods on single-task experiments."""
    single = {k: v for k, v in logs.items() if "continual" not in k}
    if not single:
        print("No single-task logs.")
        return
    
    by_ds = {}
    for k, v in single.items():
        ds = k.split("_")[0]
        by_ds.setdefault(ds, {})[method_of(k)] = v
    
    n = len(by_ds)
    if n == 0:
        return
    
    fig, axes = plt.subplots(n, 2, figsize=(14, 5*n), squeeze=False)
    for i, (ds, methods) in enumerate(by_ds.items()):
        axes[i][0].set_title(f"{ds.upper()} - Test Loss")
        axes[i][1].set_title(f"{ds.upper()} - Test Acc")
        for m, log in methods.items():
            axes[i][0].plot(log["epoch"], log["test_loss"], label=m, lw=2)
            axes[i][1].plot(log["epoch"], log["test_acc"], label=m, lw=2)
        for a in axes[i]:
            a.set(xlabel="Epoch"); a.legend(); a.grid(alpha=.3)
        axes[i][1].set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# --------------------------------------------------------------------------- #
# Summary Table
# --------------------------------------------------------------------------- #
def print_summary(logs: Dict[str, Dict]):
    """Print a comprehensive summary table with CL metrics."""
    print("\n" + "="*90)
    print("EXPERIMENT SUMMARY")
    print("="*90)
    
    single = {k: v for k, v in logs.items() if "continual" not in k}
    if single:
        print("\n[SINGLE-TASK]")
        print(f"{'Experiment':<50}{'Best Acc':<12}{'Final Loss':<12}{'Method'}")
        print("-"*90)
        for name, log in sorted(single.items()):
            if "test_acc" in log:
                best = max(log["test_acc"])
                final = log["test_loss"][-1]
                print(f"{name:<50}{best:<12.4f}{final:<12.4f}{method_of(name)}")
    
    cont = {k: v for k, v in logs.items() if "continual" in k}
    if cont:
        print("\n[CONTINUAL LEARNING]")
        print(f"{'Experiment':<45}{'AIA':<8}{'FM':<8}{'BWT':<8}{'Method':<15}{'λ'}")
        print("-"*90)
        
        for name, log in sorted(cont.items()):
            tasks = extract_tasks(name)
            metrics = compute_cl_metrics(log, tasks)
            if not metrics:
                continue
            
            aia = metrics["AIA"]
            fm = metrics["FM"]
            bwt = metrics["BWT"]
            method = method_of(name)
            lam = extract_lambda(name)
            lam_str = f"{lam:.0f}" if lam else "-"
            
            print(f"{name:<45}{aia:<8.3f}{fm:<8.3f}{bwt:<8.3f}{method:<15}{lam_str}")
    
    print("="*90)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    out = PROJECT_ROOT / "outputs"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading logs from: {out}\n")
    logs = load_all_logs(out)
    
    if not logs:
        print("\nNo logs found. Run training first.")
        return
    
    print_summary(logs)
    
    print("\nGenerating plots...")
    
    # Single-task curves (smoothed)
    for name, log in logs.items():
        if "continual" not in name:
            plot_single(log, name, figs / f"{name}_curves.png")
    
    # Continual learning grid (2x2 for 4 methods)
    plot_continual(logs, figs / "continual_learning.png")
    
    # Catastrophic forgetting curves with multi-seed averaging
    plot_continual_multi_seed(logs, figs / "forgetting_cifar100.png", "cifar100", "CIFAR-100 (5 tasks)")
    plot_continual_multi_seed(logs, figs / "forgetting_mnist_fashion.png", "mnist_fashion", "MNIST→Fashion")
    
    # Lambda sweeps
    plot_lambda_sweep(logs, figs / "lambda_sweep_tradeoff.png")
    plot_lambda_sweep_cifar(logs, figs / "lambda_sweep_cifar.png")
    
    # Method comparison
    plot_method_comparison(logs, figs / "method_comparison.png")
    
    print(f"\nAll figures saved to: {figs}")
    print("Done!")


if __name__ == "__main__":
    main()