"""
Riemannian manifold preconditioner via Diagonal Fisher Information,
plus a corrected AdamW baseline.

CHANGE LOG vs previous version:
    - AdamW now implements zero_grad(). The original version never zeroed
      gradients, so grads accumulated across steps -> the jagged loss curve
      you saw in Plot 3 was partly this bug. Baseline is now correct.
    - DiagonalFisherPreconditioner is UNCHANGED (your original method).
"""
import torch
from typing import Dict, Iterable


class DiagonalFisherPreconditioner:
    """
    Exponential moving average of the diagonal Fisher, used as a
    natural-gradient preconditioner (Riemannian manifold).

        F_t = (1 - beta) F_{t-1} + beta g^2
        theta <- theta - lr * g / (sqrt(F_t) + eps)
    """

    def __init__(self, parameters: Iterable[torch.nn.Parameter],
                 decay: float = 0.95, damping: float = 1e-4):
        self.decay = decay
        self.damping = damping
        self.fisher = {}
        self.params = []
        for i, p in enumerate(parameters):
            if p.requires_grad:
                self.fisher[i] = torch.ones_like(p)
                self.params.append((i, p))

    def update(self, parameters: Iterable[torch.nn.Parameter]):
        for i, p in enumerate(parameters):
            if p.requires_grad and p.grad is not None:
                g_sq = p.grad.data ** 2
                self.fisher[i].mul_(self.decay).add_(g_sq, alpha=1 - self.decay)

    def step(self, parameters: Iterable[torch.nn.Parameter], lr: float):
        for i, p in enumerate(parameters):
            if p.requires_grad and p.grad is not None:
                natural_grad = p.grad.data / (self.fisher[i].sqrt() + self.damping)
                p.data.add_(natural_grad, alpha=-lr)

    def state_dict(self) -> Dict:
        return {"fisher": self.fisher, "decay": self.decay, "damping": self.damping}

    def load_state_dict(self, state: Dict):
        self.fisher = state["fisher"]
        self.decay = state["decay"]
        self.damping = state["damping"]


class AdamW:
    """Standard AdamW (now with proper zero_grad)."""

    def __init__(self, parameters: Iterable[torch.nn.Parameter],
                 lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-4):
        self.params = [p for p in parameters if p.requires_grad]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.data
            if self.weight_decay != 0:
                g = g.add(p.data, alpha=self.weight_decay)
            self.m[i].mul_(self.betas[0]).add_(g, alpha=1 - self.betas[0])
            self.v[i].mul_(self.betas[1]).addcmul_(g, g, value=1 - self.betas[1])
            m_hat = self.m[i] / (1 - self.betas[0] ** self.t)
            v_hat = self.v[i] / (1 - self.betas[1] ** self.t)
            p.data.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)