"""
Physics-Informed Neural Network architecture for the damped harmonic oscillator.

Accepts input (z, ξ) and outputs predicted displacement x(z).
Supports sinusoidal and tanh activations, optional residual connections,
and Xavier initialization.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Custom activation
# ---------------------------------------------------------------------------

class SinActivation(nn.Module):
    """Learnable sinusoidal activation:  sin(ω·x)  where ω is a parameter."""

    def __init__(self, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = nn.Parameter(torch.tensor(omega_0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * x)


# ---------------------------------------------------------------------------
# PINN model
# ---------------------------------------------------------------------------

class PINN(nn.Module):
    """
    Fully-connected Physics-Informed Neural Network.

    Parameters
    ----------
    hidden_layers : int
        Number of hidden layers.
    neurons : int
        Neurons per hidden layer.
    activation : str
        ``"sin"`` for :class:`SinActivation`, ``"tanh"`` for ``nn.Tanh``.
    use_residual : bool
        If True, add skip connections every 2 layers (requires constant width).
    """

    def __init__(
        self,
        hidden_layers: int = 6,
        neurons: int = 64,
        activation: str = "sin",
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.hidden_layers = hidden_layers

        # --- Input layer ---
        self.input_layer = nn.Linear(2, neurons)

        # --- Hidden layers ---
        self.hidden = nn.ModuleList()
        for _ in range(hidden_layers):
            self.hidden.append(nn.Linear(neurons, neurons))

        # --- Output layer ---
        self.output_layer = nn.Linear(neurons, 1)

        # --- Activation ---
        if activation == "sin":
            self.act = SinActivation(omega_0=30.0)
        elif activation == "tanh":
            self.act = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # --- Initialization ---
        self._init_weights(activation)

    # -----------------------------------------------------------------
    def _init_weights(self, activation: str) -> None:
        """Xavier / SIREN-style initialization."""
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Linear):
                if activation == "sin":
                    # SIREN-style: first layer uses uniform(-1/n, 1/n),
                    # subsequent layers use uniform(-√6/n, √6/n) / omega_0
                    n_in = layer.weight.shape[1]
                    if layer is self.input_layer:
                        bound = 1.0 / n_in
                    else:
                        bound = math.sqrt(6.0 / n_in) / 30.0
                    nn.init.uniform_(layer.weight, -bound, bound)
                    if layer.bias is not None:
                        nn.init.uniform_(layer.bias, -bound, bound)
                else:
                    nn.init.xavier_normal_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    # -----------------------------------------------------------------
    def forward(self, z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        z : Tensor, shape (N, 1)
            Spatial / temporal coordinate.
        xi : Tensor, shape (N, 1)
            Damping ratio.

        Returns
        -------
        x : Tensor, shape (N, 1)
            Predicted displacement.
        """
        inp = torch.cat([z, xi], dim=1)  # (N, 2)
        h = self.act(self.input_layer(inp))

        for i, layer in enumerate(self.hidden):
            h_new = self.act(layer(h))
            # Residual connection every 2 layers
            if self.use_residual and (i % 2 == 1):
                h_new = h_new + h
            h = h_new

        return self.output_layer(h)
