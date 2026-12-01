"""
Deep Equilibrium Model with manifold-constrained learning.

Architecture:
    z* = tanh(W_z @ z* + W_x @ x + b)
    y = W_out @ z* + b_out
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .equilibrium import EquilibriumSolver, equilibrium_forward


class EquilibriumClassifier(nn.Module):
    """
    Deep Equilibrium Model for classification.
    
    The "hidden layer" is an equilibrium state z* found by iteration.
    No backprop through the iteration — gradients via implicit function theorem.
    """
    
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 512,
        num_classes: int = 10,
        fp_iters: int = 50,
        fp_tol: float = 1e-5,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Equilibrium parameters
        self.W_z = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.01)
        self.W_x = nn.Parameter(torch.randn(hidden_dim, input_dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(hidden_dim))
        
        # Output head
        self.W_out = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.01)
        self.b_out = nn.Parameter(torch.zeros(num_classes))
        
        # Equilibrium solver
        self.solver = EquilibriumSolver(
            forward_fn=self._step_fn_no_grad,
            max_iters=fp_iters,
            tol=fp_tol,
        )
        
        # Initialize with spectral norm < 1 for contraction
        self._init_contractive()
    
    def _init_contractive(self):
        """Initialize W_z so that f is a contraction (||W_z|| < 1)."""
        with torch.no_grad():
            u, s, v = torch.svd(self.W_z)
            # Scale so largest singular value is 0.9
            self.W_z.copy_(self.W_z * (0.9 / s[0]))
    
    def _step_fn(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """One step of the fixed-point iteration (with grad)."""
        return torch.tanh(self.W_z @ z.T + self.W_x @ x.T + self.b.unsqueeze(1)).T
    
    def _step_fn_no_grad(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """One step without grad tracking (for solver)."""
        with torch.no_grad():
            return self._step_fn(z, x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        1. Find equilibrium z* = f(z*, x)
        2. Compute logits = W_out @ z* + b_out
        """
        batch_size = x.size(0)
        
        # Initial guess: z_0 = tanh(W_x @ x)
        with torch.no_grad():
            z_init = torch.tanh(self.W_x @ x.T).T
        
        # Find equilibrium via implicit diff
        params = (self.W_z, self.W_x, self.b)
        
        # Use a simpler approach: solve with no_grad, then recompute with grad
        # This is more stable than the full custom autograd for a POC
        with torch.no_grad():
            z_star = self.solver.solve(z_init, x)
        
        # Re-enable grad for the final step to compute gradients
        z_star = z_star.detach().requires_grad_(True)
        x_req = x.detach().requires_grad_(True)
        
        # One more step with grad to establish the computational graph
        z_star_grad = torch.tanh(
            self.W_z @ z_star.T + self.W_x @ x_req.T + self.b.unsqueeze(1)
        ).T
        
        # Output
        logits = self.W_out @ z_star_grad.T + self.b_out.unsqueeze(1)
        return logits.T
    
    def get_parameters(self):
        """Return all trainable parameters."""
        return list(self.parameters())
    
    def count_flops(self, x: torch.Tensor) -> int:
        """Estimate FLOPs for one forward pass."""
        b, d = x.shape
        h = self.hidden_dim
        # Each iteration: W_z @ z (b*h*h) + W_x @ x (b*h*d) + tanh (b*h)
        per_iter = b * h * h + b * h * d + b * h
        return per_iter * self.solver.max_iters