"""
Publication-quality plotting for the PINN damped harmonic oscillator.

Generates:
    1. PINN vs Analytical curves  (multi-panel, per ξ)
    2. Error heatmap across (z, ξ)
    3. Training loss curves
    4. Generalisation test plots  (unseen ξ)
    5. PINN vs RK45 comparison
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

from src.model import PINN
from src.utils import analytical_solution, get_device, load_config, rk45_solution, set_seed


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------

def _setup_style(cfg: Dict) -> None:
    """Apply matplotlib style from config."""
    try:
        plt.style.use(cfg["plotting"]["style"])
    except Exception:
        plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "figure.dpi": cfg["plotting"]["dpi"],
        "savefig.bbox": "tight",
        "savefig.dpi": cfg["plotting"]["dpi"],
    })


COLORS = ["#2196F3", "#E91E63", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#795548"]


# ---------------------------------------------------------------------------
# 1. PINN vs Analytical
# ---------------------------------------------------------------------------

def plot_pinn_vs_analytical(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    xi_values: List[float],
    save_dir: Path,
    tag: str = "",
) -> None:
    """Multi-panel plot comparing PINN predictions with analytical solutions."""
    dom = cfg["domain"]
    ic = cfg["initial_conditions"]
    n_z = cfg["evaluation"]["n_z_points"]
    z_np = np.linspace(dom["z_min"], dom["z_max"], n_z)
    z_t = torch.tensor(z_np, dtype=torch.float32, device=device).unsqueeze(1)

    n = len(xi_values)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(14, 8), squeeze=False)
    axes = axes.flatten()

    model.eval()
    with torch.no_grad():
        for i, xi_val in enumerate(xi_values):
            xi_t = torch.full_like(z_t, xi_val)
            x_pred = model(z_t, xi_t).cpu().numpy().flatten()
            x_exact = analytical_solution(z_np, xi_val, ic["x0"], ic["v0"])

            ax = axes[i]
            ax.plot(z_np, x_exact, "k-", linewidth=2.0, label="Analytical")
            ax.plot(z_np, x_pred, "--", color=COLORS[i % len(COLORS)],
                    linewidth=1.8, label="PINN")
            ax.set_title(f"ξ = {xi_val:.2f}", fontweight="bold")
            ax.set_xlabel("z")
            ax.set_ylabel("x(z)")
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("PINN vs Analytical Solution", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fname = save_dir / f"pinn_vs_analytical{tag}.png"
    fig.savefig(fname)
    plt.close(fig)
    print(f"[plot] Saved → {fname}")


# ---------------------------------------------------------------------------
# 2. Error heatmap
# ---------------------------------------------------------------------------

def plot_error_heatmap(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    save_dir: Path,
) -> None:
    """2-D heatmap of absolute error across (z, ξ)."""
    dom = cfg["domain"]
    ic = cfg["initial_conditions"]

    n_z, n_xi = 300, 100
    z_arr = np.linspace(dom["z_min"], dom["z_max"], n_z)
    xi_arr = np.linspace(dom["xi_min"], dom["xi_max"], n_xi)
    Z, XI = np.meshgrid(z_arr, xi_arr)

    z_flat = torch.tensor(Z.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    xi_flat = torch.tensor(XI.flatten(), dtype=torch.float32, device=device).unsqueeze(1)

    model.eval()
    with torch.no_grad():
        x_pred = model(z_flat, xi_flat).cpu().numpy().reshape(n_xi, n_z)

    # Analytical
    x_exact = np.zeros_like(x_pred)
    for j, xi_val in enumerate(xi_arr):
        x_exact[j, :] = analytical_solution(z_arr, xi_val, ic["x0"], ic["v0"])

    error = np.abs(x_pred - x_exact)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(z_arr, xi_arr, error, shading="auto", cmap="hot_r")
    cb = fig.colorbar(im, ax=ax, label="Absolute Error")
    ax.set_xlabel("z")
    ax.set_ylabel("ξ (damping ratio)")
    ax.set_title("Absolute Error Heatmap  |  PINN − Analytical", fontweight="bold")
    plt.tight_layout()
    fname = save_dir / "error_heatmap.png"
    fig.savefig(fname)
    plt.close(fig)
    print(f"[plot] Saved → {fname}")


# ---------------------------------------------------------------------------
# 3. Training loss curves
# ---------------------------------------------------------------------------

def plot_training_loss(save_dir: Path, cfg: Dict) -> None:
    """Plot loss components (total, PDE, IC) and adaptive weights over epochs."""
    history_path = save_dir / "training_history.json"
    if not history_path.exists():
        print("[plot] training_history.json not found — skipping loss plot.")
        return

    with open(history_path) as f:
        history = json.load(f)

    epochs = history["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Total loss
    axes[0].semilogy(epochs, history["loss_total"], "b-", linewidth=1.2)
    axes[0].set_title("Total Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    # Component losses
    axes[1].semilogy(epochs, history["loss_pde"], label="PDE residual", linewidth=1.2)
    axes[1].semilogy(epochs, history["loss_ic"], label="IC loss", linewidth=1.2)
    axes[1].set_title("Loss Components", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Adaptive weights
    axes[2].plot(epochs, history["lambda_pde"], label="λ_pde", linewidth=1.2)
    axes[2].plot(epochs, history["lambda_ic"], label="λ_ic", linewidth=1.2)
    axes[2].set_title("Adaptive Weights", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Training Dynamics", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fname = save_dir / "training_loss.png"
    fig.savefig(fname)
    plt.close(fig)
    print(f"[plot] Saved → {fname}")


# ---------------------------------------------------------------------------
# 4. Generalisation test
# ---------------------------------------------------------------------------

def plot_generalization(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    save_dir: Path,
) -> None:
    """Plot predictions on unseen ξ values."""
    xi_test = cfg["evaluation"]["xi_test_values"]
    plot_pinn_vs_analytical(model, cfg, device, xi_test, save_dir, tag="_generalization")


# ---------------------------------------------------------------------------
# 5. PINN vs RK45
# ---------------------------------------------------------------------------

def plot_pinn_vs_rk45(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    save_dir: Path,
) -> None:
    """Compare PINN predictions with RK45 numerical solution."""
    dom = cfg["domain"]
    ic = cfg["initial_conditions"]
    n_z = cfg["evaluation"]["n_z_points"]
    z_np = np.linspace(dom["z_min"], dom["z_max"], n_z)
    z_t = torch.tensor(z_np, dtype=torch.float32, device=device).unsqueeze(1)

    xi_values = [0.1, 0.25, 0.4]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    model.eval()
    with torch.no_grad():
        for i, xi_val in enumerate(xi_values):
            xi_t = torch.full_like(z_t, xi_val)
            x_pinn = model(z_t, xi_t).cpu().numpy().flatten()
            x_rk45 = rk45_solution(z_np, xi_val, ic["x0"], ic["v0"])
            x_exact = analytical_solution(z_np, xi_val, ic["x0"], ic["v0"])

            ax = axes[i]
            ax.plot(z_np, x_exact, "k-", linewidth=2.0, label="Analytical")
            ax.plot(z_np, x_rk45, "g--", linewidth=1.8, label="RK45")
            ax.plot(z_np, x_pinn, "r:", linewidth=1.8, label="PINN")
            ax.set_title(f"ξ = {xi_val:.2f}", fontweight="bold")
            ax.set_xlabel("z")
            ax.set_ylabel("x(z)")
            ax.legend()
            ax.grid(True, alpha=0.3)

    fig.suptitle("PINN vs RK45 vs Analytical", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fname = save_dir / "pinn_vs_rk45.png"
    fig.savefig(fname)
    plt.close(fig)
    print(f"[plot] Saved → {fname}")


# ---------------------------------------------------------------------------
# 6. Solution surface (3D-ish)
# ---------------------------------------------------------------------------

def plot_solution_surface(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    save_dir: Path,
) -> None:
    """3-D surface plot of x(z, ξ)."""
    dom = cfg["domain"]
    n_z, n_xi = 200, 80
    z_arr = np.linspace(dom["z_min"], dom["z_max"], n_z)
    xi_arr = np.linspace(dom["xi_min"], dom["xi_max"], n_xi)
    Z, XI = np.meshgrid(z_arr, xi_arr)

    z_flat = torch.tensor(Z.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    xi_flat = torch.tensor(XI.flatten(), dtype=torch.float32, device=device).unsqueeze(1)

    model.eval()
    with torch.no_grad():
        x_pred = model(z_flat, xi_flat).cpu().numpy().reshape(n_xi, n_z)

    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(Z, XI, x_pred, cmap="viridis", alpha=0.85, edgecolor="none")
    ax.set_xlabel("z")
    ax.set_ylabel("ξ")
    ax.set_zlabel("x(z)")
    ax.set_title("PINN Solution Surface  x(z, ξ)", fontweight="bold")
    plt.tight_layout()
    fname = save_dir / "solution_surface.png"
    fig.savefig(fname)
    plt.close(fig)
    print(f"[plot] Saved → {fname}")


# ---------------------------------------------------------------------------
# Master plotting routine
# ---------------------------------------------------------------------------

def generate_all_plots(config_path: str = "config.yaml") -> None:
    """Generate all plots from a trained checkpoint."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device()

    # Load model
    mcfg = cfg["model"]
    model = PINN(
        hidden_layers=mcfg["hidden_layers"],
        neurons=mcfg["neurons_per_layer"],
        activation=mcfg["activation"],
        use_residual=mcfg["use_residual"],
    ).to(device)

    save_dir = Path(cfg["plotting"]["save_dir"])
    ckpt = torch.load(save_dir / "pinn_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _setup_style(cfg)

    # Generate all plots
    xi_train = cfg["evaluation"]["xi_train_values"]
    plot_pinn_vs_analytical(model, cfg, device, xi_train, save_dir, tag="_train")
    plot_error_heatmap(model, cfg, device, save_dir)
    plot_training_loss(save_dir, cfg)
    plot_generalization(model, cfg, device, save_dir)
    plot_pinn_vs_rk45(model, cfg, device, save_dir)
    plot_solution_surface(model, cfg, device, save_dir)

    print("\n[plot] All plots generated ✓")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    generate_all_plots()
