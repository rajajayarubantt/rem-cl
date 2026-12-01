"""
Elastic Weight Consolidation (EWC) regularizer.

EWC is a LOSS PENALTY, not an optimizer. It is orthogonal to the
Diagonal Fisher manifold preconditioner and can be combined with it.

Math (Kirkpatrick et al., 2017):
    L_total(theta) = L_new(theta) + (lambda/2) * sum_t sum_i F_i^t (theta_i - theta_i*^t)^2

where:
    - theta_i*^t  = optimal weights after learning task t (frozen snapshot)
    - F_i^t       = diagonal Fisher of task t = E[(dL_t/dtheta_i)^2] (frozen snapshot)
    - lambda      = strength of the consolidation penalty

We keep a LIST of (optimal, fisher) snapshots so the method generalizes
to N tasks, not just 2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class EWCRegularizer:
    """Maintains frozen Fisher + weight snapshots for every past task."""

    def __init__(self):
        # Each entry: {"optimal": {name: tensor}, "fisher": {name: tensor}}
        self.tasks: List[Dict[str, Dict[str, torch.Tensor]]] = []

    @property
    def enabled(self) -> bool:
        return len(self.tasks) > 0

    @torch.no_grad()
    def _zero(self, p):
        return torch.zeros_like(p)

    def snapshot(self, model: nn.Module, loader, device,
                 n_batches: int = 100, damping: float = 1e-8):
        """
        Estimate the diagonal Fisher of the CURRENT task and freeze it,
        together with the current weights as the 'optimal' point.

        F_i = E_batch[ (dL/dtheta_i)^2 ]   (computed on THIS task's data)
        """
        was_training = model.training
        model.eval()

        fisher: Dict[str, torch.Tensor] = {}
        optimal: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                fisher[name] = torch.zeros_like(p)
                optimal[name] = p.data.clone()

        count = 0
        for x, y in loader:
            if count >= n_batches:
                break
            x, y = x.to(device), y.to(device)
            model.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += p.grad.data ** 2
            count += 1

        denom = max(count, 1)
        for name in fisher:
            fisher[name].div_(denom)
            fisher[name].add_(damping)  # numerical stability

        self.tasks.append({"optimal": optimal, "fisher": fisher})

        if was_training:
            model.train()

        print(f"  [EWC] Snapshot taken for task #{len(self.tasks)} "
              f"(Fisher estimated over {count} batches)")

    def penalty(self, model: nn.Module, lambda_ewc: float) -> torch.Tensor:
        """
        Returns the EWC penalty term (a differentiable scalar tensor).
        Zero if no past tasks.
        """
        if not self.tasks:
            return torch.tensor(0.0, device=next(model.parameters()).device)

        pen = torch.tensor(0.0, device=next(model.parameters()).device)
        for task in self.tasks:
            opt = task["optimal"]
            fis = task["fisher"]
            for name, p in model.named_parameters():
                if name in fis:
                    diff = p - opt[name]
                    pen = pen + (fis[name] * diff ** 2).sum()
        return 0.5 * lambda_ewc * pen

    def state_dict(self) -> Dict:
        return {
            "tasks": [
                {"optimal": t["optimal"], "fisher": t["fisher"]}
                for t in self.tasks
            ]
        }

    def load_state_dict(self, state: Dict):
        self.tasks = state["tasks"]