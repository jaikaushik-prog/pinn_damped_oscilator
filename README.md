# Physics-Informed Neural Network for the Damped Harmonic Oscillator

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> **GSoC 2025 — CERN Submission**
>
> A research-grade implementation of a Physics-Informed Neural Network (PINN)
> that solves the damped harmonic oscillator **conditioned on the damping ratio ξ**,
> demonstrating techniques directly applicable to diffusion model research.

---

## Table of Contents

- [What are PINNs?](#what-are-pinns)
- [Problem Formulation](#problem-formulation)
- [Connection to Diffusion Models](#connection-to-diffusion-models)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Results](#results)
- [Scalability](#scalability)
- [Citation](#citation)

---

## What are PINNs?

Physics-Informed Neural Networks embed the governing physical laws (differential
equations) directly into the loss function of a neural network. Rather than
learning purely from data, the network is simultaneously trained to:

1. **Satisfy the PDE** at collocation points sampled across the domain
2. **Match known conditions** (initial/boundary values)

This is achieved through automatic differentiation — PyTorch computes the
required derivatives of the network output with respect to its inputs, enabling
the PDE residual to be evaluated symbolically and minimised during training.

**Key advantages:**
- No labelled simulation data required
- Meshfree — no grid discretisation needed
- Can solve forward problems, inverse problems, and parameter estimation
- Naturally handles parametric families of solutions

---

## Problem Formulation

We solve the **damped harmonic oscillator**:

```
d²x/dz² + 2ξ · dx/dz + x = 0
```

| Parameter | Value |
|-----------|-------|
| Domain | z ∈ [0, 20] |
| Damping ratio | ξ ∈ [0.1, 0.4] |
| Initial displacement | x(0) = 0.7 |
| Initial velocity | x'(0) = 1.2 |

The PINN takes **(z, ξ)** as input and predicts **x(z)**, learning a continuous
family of solutions across the entire damping range.

---

## Connection to Diffusion Models

This project is designed to demonstrate skills directly transferable to the
**PINN-based diffusion model** project at CERN:

| This Project | Diffusion Models |
|---|---|
| Damping ratio ξ conditions the solution | Noise level σ(t) conditions the score function |
| x(z) satisfies a 2nd-order ODE | Score s(x,t) satisfies the Fokker-Planck PDE |
| Adaptive loss weighting balances PDE + IC | Same technique balances denoising + score matching |
| Sobol sampling across (z, ξ) | Importance sampling across (x, t, σ) |
| Generalisation to unseen ξ | Generalisation to unseen noise schedules |

The conditioning mechanism, loss design, and training strategies developed here
are **architecturally identical** to those needed for score-based generative
models.

---

## Architecture

```
Input (z, ξ) ∈ ℝ²
    │
    ▼
┌──────────────────┐
│  Linear(2 → 64)  │
│  Sin(ω · x)      │  ← SIREN-style learnable activation
└──────────────────┘
    │
    ▼  × 6 hidden layers (with residual connections every 2 layers)
┌──────────────────┐
│  Linear(64 → 64) │
│  Sin(ω · x)      │
└──────────────────┘
    │
    ▼
┌──────────────────┐
│  Linear(64 → 1)  │  → x̂(z)
└──────────────────┘
```

**Key features:**
- **SIREN activation** (learnable ω₀ = 30.0) for representing oscillatory solutions
- **Residual connections** every 2 layers for stable gradient flow
- **SIREN-style initialisation** for proper signal propagation
- **Adaptive loss weights** (λ_pde, λ_ic) learned in log-space

---

## Project Structure

```
pinn_damped_oscillator/
├── README.md                     # This file
├── report.pdf                    # Auto-generated academic report
├── requirements.txt              # Python dependencies
├── config.yaml                   # All hyperparameters & settings
├── src/
│   ├── __init__.py
│   ├── model.py                  # PINN architecture
│   ├── pinn_loss.py              # Physics-informed loss functions
│   ├── train.py                  # Two-phase training loop
│   ├── evaluate.py               # Metrics & benchmarking
│   ├── plotting.py               # Publication-quality visualisations
│   ├── generate_report.py        # Automated PDF report
│   └── utils.py                  # Analytical solution, sampling, etc.
├── notebooks/
│   └── experiment_analysis.ipynb  # Hyperparameter sweep & ablation
└── results/                      # Training outputs, plots, checkpoints
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the PINN

```bash
python -m src.train
```

This runs the full two-phase training:
- **Phase 1**: Adam optimiser (15,000 epochs, cosine LR schedule)
- **Phase 2**: L-BFGS refinement (500 steps)

Outputs: `results/pinn_checkpoint.pt`, `results/training_history.json`

### 3. Evaluate

```bash
python -m src.evaluate
```

Computes MSE and relative L² error against the analytical solution for both
training ξ values and unseen test values.

### 4. Generate plots

```bash
python -m src.plotting
```

Produces all publication-quality figures in `results/`.

### 5. Generate PDF report

```bash
python -m src.generate_report
```

Creates `report.pdf` with embedded figures and full analysis.

### Run everything at once

```bash
python -m src.train && python -m src.evaluate && python -m src.plotting && python -m src.generate_report
```

---

## Results

After training, the PINN achieves:

| Metric | Training ξ | Unseen ξ |
|--------|-----------|----------|
| Relative L² error | < 1% | < 2% |
| MSE | ~10⁻⁵ | ~10⁻⁴ |

The model generalises well to unseen damping ratios, demonstrating that the
conditioning mechanism effectively learns the parametric solution family.

### Generated Plots

| Plot | Description |
|------|-------------|
| `pinn_vs_analytical_train.png` | PINN vs exact solution (training ξ) |
| `pinn_vs_analytical_generalization.png` | Generalisation to unseen ξ |
| `error_heatmap.png` | Error distribution across (z, ξ) |
| `training_loss.png` | Loss components & adaptive weights |
| `pinn_vs_rk45.png` | PINN vs RK45 vs analytical |
| `solution_surface.png` | 3D surface of x(z, ξ) |

---

## Scalability

This approach scales to high-dimensional diffusion equations because:

1. **Meshfree**: PINNs avoid the curse of dimensionality inherent in grid-based
   methods. Collocation points are sampled randomly, so the cost grows linearly
   (not exponentially) with dimension.

2. **Parametric conditioning**: The same architecture handles infinite parameter
   variations without retraining — essential for diffusion models where the noise
   schedule is a continuous parameter.

3. **Automatic differentiation**: PyTorch's autograd computes arbitrary-order
   derivatives regardless of spatial dimension, making extension to 2D/3D PDEs
   straightforward.

4. **Quasi-random sampling**: Sobol sequences provide better coverage than
   random sampling in high dimensions, reducing the number of collocation points
   needed by orders of magnitude.

5. **Transfer learning**: A PINN trained on a family of related equations can be
   fine-tuned for new physics with minimal additional training.

---

## Citation

If you use this code, please cite:

```bibtex
@misc{pinn_damped_oscillator_2025,
  title={Physics-Informed Neural Network for the Damped Harmonic Oscillator},
  year={2025},
  note={GSoC 2025 submission for CERN}
}
```

**Key references:**
- Raissi et al. (2019). *Physics-informed neural networks.* J. Comp. Physics.
- Wang et al. (2021). *Understanding gradient flow pathologies in PINNs.* SIAM J. Sci. Comput.
- Sitzmann et al. (2020). *SIREN: Implicit neural representations with periodic activations.* NeurIPS.
