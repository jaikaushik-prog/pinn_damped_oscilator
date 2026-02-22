"""
Utility functions for the PINN Damped Harmonic Oscillator project.

Provides:
    - Reproducibility (seed control)
    - Device selection (CUDA / CPU)
    - YAML configuration loading
    - Analytical solution of the damped harmonic oscillator
    - Numerical RK45 baseline (scipy)
    - Sobol quasi-random sampling for collocation points
"""

import os
import random
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
import yaml
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Reproducibility & device
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return best available device (CUDA ▸ CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(path: Union[str, Path] = "config.yaml") -> Dict:
    """Load YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Analytical solution
# ---------------------------------------------------------------------------

def analytical_solution(
    z: np.ndarray,
    xi: float,
    x0: float = 0.7,
    v0: float = 1.2,
) -> np.ndarray:
    """
    Exact solution of  x'' + 2ξ x' + x = 0  with  x(0)=x0, x'(0)=v0.

    Handles three regimes:
      • Underdamped  (ξ < 1):  x = e^{-ξz} [A cos(ω_d z) + B sin(ω_d z)]
      • Critically damped (ξ = 1):  x = (A + Bz) e^{-z}
      • Overdamped  (ξ > 1):  x = A e^{r1 z} + B e^{r2 z}
    """
    tol = 1e-12
    if xi < 1.0 - tol:
        # Underdamped
        omega_d = np.sqrt(1.0 - xi ** 2)
        A = x0
        B = (v0 + xi * x0) / omega_d
        return np.exp(-xi * z) * (A * np.cos(omega_d * z) + B * np.sin(omega_d * z))
    elif xi > 1.0 + tol:
        # Overdamped
        s = np.sqrt(xi ** 2 - 1.0)
        r1 = -xi + s
        r2 = -xi - s
        B = (v0 - r1 * x0) / (r2 - r1)
        A = x0 - B
        return A * np.exp(r1 * z) + B * np.exp(r2 * z)
    else:
        # Critically damped
        A = x0
        B = v0 + x0
        return (A + B * z) * np.exp(-z)


# ---------------------------------------------------------------------------
# Numerical baseline (Runge-Kutta 4/5)
# ---------------------------------------------------------------------------

def rk45_solution(
    z: np.ndarray,
    xi: float,
    x0: float = 0.7,
    v0: float = 1.2,
) -> np.ndarray:
    """
    Solve  x'' + 2ξ x' + x = 0  numerically with RK45.

    Returns x(z) evaluated at the supplied grid.
    """
    def ode_system(t, y):
        # y = [x, dx/dz]
        return [y[1], -2.0 * xi * y[1] - y[0]]

    sol = solve_ivp(
        ode_system,
        t_span=(z.min(), z.max()),
        y0=[x0, v0],
        method="RK45",
        t_eval=z,
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.y[0]


# ---------------------------------------------------------------------------
# Sobol quasi-random sampling
# ---------------------------------------------------------------------------

def sobol_sample(
    n: int,
    z_range: Tuple[float, float],
    xi_range: Tuple[float, float],
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Draw *n* Sobol quasi-random points in [z_min, z_max] × [ξ_min, ξ_max].

    Returns (z, xi) each of shape (n, 1) on *device*, with gradients enabled
    for z (needed for autograd).
    """
    sobol_engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    points = sobol_engine.draw(n).to(device)  # shape (n, 2) in [0, 1]^2

    z = points[:, 0:1] * (z_range[1] - z_range[0]) + z_range[0]
    xi = points[:, 1:2] * (xi_range[1] - xi_range[0]) + xi_range[0]

    z.requires_grad_(True)
    return z, xi


def ic_sample(
    n: int,
    xi_range: Tuple[float, float],
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample *n* initial-condition points at z=0 with random ξ values.

    Returns (z_ic, xi_ic) each of shape (n, 1) with grad enabled on z_ic.
    """
    z_ic = torch.zeros(n, 1, device=device, requires_grad=True)
    xi_ic = (
        torch.rand(n, 1, device=device) * (xi_range[1] - xi_range[0])
        + xi_range[0]
    )
    return z_ic, xi_ic
