"""
Equilibrium solver with implicit differentiation.

Core idea: find z* such that z* = f(z*, x, θ), then compute gradients
via the implicit function theorem WITHOUT backpropagating through iterations.
"""
import torch
import torch.nn as nn
import torch.autograd as autograd
from typing import Callable, Tuple


class EquilibriumSolver:
    """
    Finds the fixed point z* = f(z*, x) via Anderson-accelerated iteration.
    
    Math:
        z_{k+1} = g(z_k, x)
        z* = lim_{k->inf} z_k  (if g is contractive)
    
    Gradient via implicit function theorem:
        dz*/dx = (I - dg/dz)^{-1} · dg/dx
    """
    
    def __init__(
        self,
        forward_fn: Callable,
        max_iters: int = 50,
        tol: float = 1e-5,
        backtrack: bool = True,
    ):
        self.forward_fn = forward_fn
        self.max_iters = max_iters
        self.tol = tol
        self.backtrack = backtrack
    
    def solve(self, z_init: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Find equilibrium z* via fixed-point iteration."""
        z = z_init
        for i in range(self.max_iters):
            z_new = self.forward_fn(z, x)
            
            # Check convergence
            diff = (z_new - z).abs().max().item()
            if diff < self.tol:
                break
            
            # Optional: Anderson acceleration (simple momentum)
            if self.backtrack and i > 0:
                z_new = 0.8 * z_new + 0.2 * z
            
            z = z_new
        
        return z.detach().requires_grad_(True)


class EquilibriumFunction(autograd.Function):
    """
    Custom autograd function implementing implicit differentiation.
    
    Forward: find z* = f(z*, x)
    Backward: use implicit function theorem
    """
    
    @staticmethod
    def forward(ctx, z_init, x, *params):
        """Forward pass: find equilibrium."""
        # Extract the forward function from params (stored in module)
        forward_fn = params[0]  # We'll pass this specially
        solver = params[1]
        
        # Detach params for the solver (we don't want grad through iterations)
        with torch.no_grad():
            z_star = solver.solve(z_init, x)
        
        # Save for backward
        ctx.save_for_backward(z_star, x)
        ctx.params = params[2:]  # Actual model parameters
        ctx.forward_fn = forward_fn
        ctx.solver = solver
        
        return z_star
    
    @staticmethod
    def backward(ctx, grad_z_star):
        """
        Backward pass via implicit function theorem.
        
        At equilibrium: z* = f(z*, x, θ)
        Differentiating: dz* = (∂f/∂z) dz* + (∂f/∂θ) dθ + (∂f/∂x) dx
        
        Solving for gradient: 
            grad_θ = (I - ∂f/∂z)^{-T} · grad_z* · ∂f/∂θ
        """
        z_star, x = ctx.saved_tensors
        params = ctx.params
        forward_fn = ctx.forward_fn
        
        # Enable grad for Jacobian computation
        z_star = z_star.detach().requires_grad_(True)
        x = x.detach().requires_grad_(True)
        params = tuple(p.detach().requires_grad_(True) for p in params)
        
        # Compute f(z*, x, θ)
        f_val = forward_fn(z_star, x)
        
        # Solve: (I - ∂f/∂z)^T · v = grad_z_star  for v
        # Using fixed-point iteration on the transpose system
        v = grad_z_star.clone()
        for _ in range(10):
            # Compute vjp: v^T · ∂f/∂z
            (vjp,) = torch.autograd.grad(
                f_val, z_star, grad_outputs=v, retain_graph=True
            )
            v = grad_z_star + vjp
        
        # Now compute gradients w.r.t. parameters
        # grad_θ = v^T · ∂f/∂θ
        param_grads = torch.autograd.grad(
            f_val, params, grad_outputs=v, allow_unused=True
        )
        
        # Return gradients: (None for z_init, None for x, then param grads)
        return (None, None) + tuple(
            g if g is not None else torch.zeros_like(p)
            for g, p in zip(param_grads, params)
        )


def equilibrium_forward(forward_fn, z_init, x, params, solver):
    """
    Wrapper that uses the custom autograd function.
    
    Args:
        forward_fn: function (z, x) -> z_new
        z_init: initial guess for z
        x: input
        params: tuple of model parameters
        solver: EquilibriumSolver instance
    
    Returns:
        z*: equilibrium state with correct gradients
    """
    return EquilibriumFunction.apply(z_init, x, forward_fn, solver, *params)