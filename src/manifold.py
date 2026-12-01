"""
Riemannian manifold preconditioner via Diagonal Fisher Information.

The Fisher Information Matrix defines a natural geometry on parameter space.
Using F^{-1} as a preconditioner gives the "natural gradient" which is
invariant to reparameterization and often converges faster.

For efficiency, we use the DIAGONAL approximation:
    F_ii = E[(∂L/∂θ_i)²]
"""
import torch
from typing import Dict, Iterable


class DiagonalFisherPreconditioner:
    """
    Maintains an exponential moving average of the diagonal Fisher.
    
    Update rule:
        F_t = (1 - β) · F_{t-1} + β · g²
        θ_{t+1} = θ_t - η · g / (F_t + ε)
    
    This is equivalent to a Riemannian gradient descent on the 
    Fisher-induced manifold.
    """
    
    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        decay: float = 0.95,
        damping: float = 1e-4,
    ):
        self.decay = decay
        self.damping = damping
        
        # Initialize Fisher diagonal to ones (flat manifold)
        self.fisher = {}
        self.params = []
        for i, p in enumerate(parameters):
            if p.requires_grad:
                self.fisher[i] = torch.ones_like(p)
                self.params.append((i, p))
    
    def update(self, parameters: Iterable[torch.nn.Parameter]):
        """Update Fisher estimate with current gradients."""
        for i, p in enumerate(parameters):
            if p.requires_grad and p.grad is not None:
                g_sq = p.grad.data ** 2
                self.fisher[i].mul_(self.decay).add_(g_sq, alpha=1 - self.decay)
    
    def step(self, parameters: Iterable[torch.nn.Parameter], lr: float):
        """Apply natural gradient update."""
        for i, p in enumerate(parameters):
            if p.requires_grad and p.grad is not None:
                # Natural gradient: F^{-1} · g
                natural_grad = p.grad.data / (self.fisher[i].sqrt() + self.damping)
                p.data.add_(natural_grad, alpha=-lr)
    
    def state_dict(self) -> Dict:
        return {"fisher": self.fisher, "decay": self.decay, "damping": self.damping}
    
    def load_state_dict(self, state: Dict):
        self.fisher = state["fisher"]
        self.decay = state["decay"]
        self.damping = state["damping"]


class AdamW:
    """Standard AdamW for baseline comparison."""
    
    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ):
        self.params = [p for p in parameters if p.requires_grad]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0
    
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            
            g = p.grad.data
            
            # Weight decay
            if self.weight_decay != 0:
                g = g.add(p.data, alpha=self.weight_decay)
            
            # Moment updates
            self.m[i].mul_(self.betas[0]).add_(g, alpha=1 - self.betas[0])
            self.v[i].mul_(self.betas[1]).addcmul_(g, g, value=1 - self.betas[1])
            
            # Bias correction
            m_hat = self.m[i] / (1 - self.betas[0] ** self.t)
            v_hat = self.v[i] / (1 - self.betas[1] ** self.t)
            
            p.data.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)
    
    def zero_grad(self):
        for p in self.params:  # use whatever attribute name your class stores params under
            p.grad = None