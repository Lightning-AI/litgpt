# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import torch
from torch.optim import Optimizer
from typing import Tuple, Optional


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Newton-Schulz iteration for matrix normalization.
    
    Args:
        G: Input gradient tensor (must be 2D)
        steps: Number of Newton-Schulz iterations
        eps: Small constant for numerical stability
        
    Returns:
        Normalized gradient matrix
    """
    assert G.ndim == 2
    
    a, b, c = (3.4445, -4.7750, 2.0315)
    
    X = G.bfloat16()
    X /= X.norm() + eps
    
    if G.size(0) > G.size(1):
        X = X.T
    
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    
    if G.size(0) > G.size(1):
        X = X.T
    
    return X


class Muon(Optimizer):
    """Muon Optimizer.
    
    An optimizer using Newton-Schulz iteration for gradient preconditioning.
    
    Args:
        params: Iterable of parameters to optimize
        lr: Learning rate (default: 0.001)
        weight_decay: Weight decay coefficient (default: 0.1)
        momentum: Momentum coefficient (default: 0.95)
        nesterov: Whether to use Nesterov momentum (default: True)
        ns_steps: Number of Newton-Schulz iterations (default: 5)
        eps: Small constant for numerical stability (default: 1e-7)
        ns_coefficients: Coefficients for Newton-Schulz iteration (default: (3.4445, -4.775, 2.0315))
        adjust_lr_fn: Learning rate adjustment function (default: "original")
    """
    
    def __init__(
        self,
        params,
        lr: float = 0.001,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        ns_coefficients: Tuple[float, float, float] = (3.4445, -4.775, 2.0315),
        adjust_lr_fn: str = "original",
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid eps value: {eps}")
        if not ns_steps > 0:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            ns_coefficients=ns_coefficients,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.
        
        Args:
            closure: A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            ns_coefficients = group["ns_coefficients"]
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Muon optimizer does not support sparse gradients")
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                exp_avg = state["exp_avg"]
                state["step"] += 1
                
                # Apply weight decay
                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)
                
                # Update momentum buffer
                exp_avg.mul_(momentum).add_(grad, alpha=1 - momentum)
                
                # Apply Nesterov momentum if enabled
                if nesterov:
                    grad = grad.add(exp_avg, alpha=momentum)
                else:
                    grad = exp_avg
                
                # Apply Newton-Schulz preconditioning for 2D parameters
                if grad.ndim == 2:
                    # Reshape for Newton-Schulz if needed
                    orig_shape = grad.shape
                    G = grad.view(grad.size(0), -1)
                    
                    if G.size(1) > 0:
                        a, b, c = ns_coefficients
                        
                        # Normalize
                        X = G.bfloat16()
                        X = X / (X.norm() + eps)
                        
                        # Transpose if needed
                        transposed = False
                        if G.size(0) > G.size(1):
                            X = X.T
                            transposed = True
                        
                        # Newton-Schulz iterations
                        for _ in range(ns_steps):
                            A = X @ X.T
                            B = b * A + c * A @ A
                            X = a * X + B @ X
                        
                        # Transpose back if needed
                        if transposed:
                            X = X.T
                        
                        # Reshape and apply preconditioning
                        X = X.view(orig_shape)
                        grad = X.to(grad.dtype)
                
                # Update parameters
                p.add_(grad, alpha=-lr)
        
        return loss
