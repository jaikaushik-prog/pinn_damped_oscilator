"""
Physics-informed loss functions for the damped harmonic oscillator PINN.

Computes:
    - PDE residual loss:  r = x'' + 2ξx' + x  (should → 0)
    - Initial condition loss:  x(0)=x0,  x'(0)=v0
    - Adaptive loss weighting  (learnable log-scale parameters)
"""

import torch
import torch.nn as nn
from typing import Tuple


# ---------------------------------------------------------------------------
# Adaptive loss weights
# ---------------------------------------------------------------------------

class AdaptiveLossWeights(nn.Module):
    """
    Learnable loss weights via the log-barrier parameterisation of
    `Wang et al. (2021) — Understanding and mitigating gradient flow
    pathologies in PINNs`.

    Each weight is  λ_k = exp(s_k)  where  s_k  is a learnable scalar.
    """

    def __init__(self, lambda_pde: float = 1.0, lambda_ic: float = 100.0):
        super().__init__()
        self.log_lambda_pde = nn.Parameter(
            torch.tensor(lambda_pde).log()
        )
        self.log_lambda_ic = nn.Parameter(
            torch.tensor(lambda_ic).log()
        )

    @property
    def lambda_pde(self) -> torch.Tensor:
        return self.log_lambda_pde.exp()

    @property
    def lambda_ic(self) -> torch.Tensor:
        return self.log_lambda_ic.exp()


# ---------------------------------------------------------------------------
# Derivative helpers
# ---------------------------------------------------------------------------

def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute ∂outputs/∂inputs via autograd (keeping the graph)."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


# ---------------------------------------------------------------------------
# PDE residual
# ---------------------------------------------------------------------------

def compute_pde_residual(
    model: nn.Module,
    z: torch.Tensor,
    xi: torch.Tensor,
) -> torch.Tensor:
    """
    Evaluate the PDE residual  r = x'' + 2ξ x' + x.

    Parameters
    ----------
    model : PINN model  (z, ξ) → x
    z : Tensor (N, 1), requires_grad=True
    xi : Tensor (N, 1)

    Returns
    -------
    residual : Tensor (N, 1)
    """
    x = model(z, xi)
    dx_dz = _grad(x, z)            # first derivative
    d2x_dz2 = _grad(dx_dz, z)      # second derivative
    residual = d2x_dz2 + 2.0 * xi * dx_dz + x
    return residual


# ---------------------------------------------------------------------------
# Initial condition loss
# ---------------------------------------------------------------------------

def compute_ic_loss(
    model: nn.Module,
    z_ic: torch.Tensor,
    xi_ic: torch.Tensor,
    x0: float = 0.7,
    v0: float = 1.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute IC losses for x(0) = x0 and x'(0) = v0.

    Returns (loss_x0, loss_v0) each as scalar tensors.
    """
    x_pred = model(z_ic, xi_ic)
    dx_dz = _grad(x_pred, z_ic)

    loss_x0 = torch.mean((x_pred - x0) ** 2)
    loss_v0 = torch.mean((dx_dz - v0) ** 2)
    return loss_x0, loss_v0


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------

def pinn_loss(
    model: nn.Module,
    z_coll: torch.Tensor,
    xi_coll: torch.Tensor,
    z_ic: torch.Tensor,
    xi_ic: torch.Tensor,
    weights: AdaptiveLossWeights,
    x0: float = 0.7,
    v0: float = 1.2,
) -> Tuple[torch.Tensor, dict]:
    """
    Total physics-informed loss.

    L = λ_pde · L_pde  +  λ_ic · (L_x0 + L_v0)

    Returns
    -------
    total_loss : scalar Tensor
    components : dict  with individual loss values (detached floats)
    """
    # PDE residual
    residual = compute_pde_residual(model, z_coll, xi_coll)
    loss_pde = torch.mean(residual ** 2)

    # Initial conditions
    loss_x0, loss_v0 = compute_ic_loss(model, z_ic, xi_ic, x0, v0)
    loss_ic = loss_x0 + loss_v0

    # Weighted total
    total = weights.lambda_pde * loss_pde + weights.lambda_ic * loss_ic

    components = {
        "loss_total": total.item(),
        "loss_pde": loss_pde.item(),
        "loss_ic": loss_ic.item(),
        "loss_x0": loss_x0.item(),
        "loss_v0": loss_v0.item(),
        "lambda_pde": weights.lambda_pde.item(),
        "lambda_ic": weights.lambda_ic.item(),
    }
    return total, components
