"""
Evaluation module for the PINN damped harmonic oscillator.

Computes:
    - MSE and relative L² error per damping ratio
    - Comparison with analytical and RK45 solutions
    - Generalization metrics on unseen ξ values
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.model import PINN
from src.utils import (
    analytical_solution,
    get_device,
    load_config,
    rk45_solution,
    set_seed,
)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def relative_l2_error(pred: np.ndarray, exact: np.ndarray) -> float:
    """Compute  ‖pred − exact‖₂ / ‖exact‖₂."""
    return float(np.linalg.norm(pred - exact) / (np.linalg.norm(exact) + 1e-16))


def mse(pred: np.ndarray, exact: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((pred - exact) ** 2))


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: PINN,
    cfg: Dict,
    device: torch.device,
    xi_values: List[float],
    label: str = "train",
) -> Dict:
    """
    Evaluate model on a list of ξ values.

    Returns dict mapping each ξ → {mse, rel_l2, pinn_pred, analytical, rk45}.
    """
    dom = cfg["domain"]
    ic = cfg["initial_conditions"]
    n_z = cfg["evaluation"]["n_z_points"]

    z_np = np.linspace(dom["z_min"], dom["z_max"], n_z)
    z_t = torch.tensor(z_np, dtype=torch.float32, device=device).unsqueeze(1)

    results = {}
    model.eval()
    with torch.no_grad():
        for xi_val in xi_values:
            xi_t = torch.full_like(z_t, xi_val)
            x_pred = model(z_t, xi_t).cpu().numpy().flatten()
            x_exact = analytical_solution(z_np, xi_val, ic["x0"], ic["v0"])
            x_rk45 = rk45_solution(z_np, xi_val, ic["x0"], ic["v0"])

            results[xi_val] = {
                "mse": mse(x_pred, x_exact),
                "rel_l2": relative_l2_error(x_pred, x_exact),
                "mse_vs_rk45": mse(x_pred, x_rk45),
                "pinn_pred": x_pred,
                "analytical": x_exact,
                "rk45": x_rk45,
                "z": z_np,
            }

    return results


# ---------------------------------------------------------------------------
# Main evaluation routine
# ---------------------------------------------------------------------------

def evaluate(config_path: str = "config.yaml") -> Dict:
    """Load checkpoint, evaluate on train & test ξ values, and save results."""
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

    results_dir = Path(cfg["plotting"]["save_dir"])
    ckpt = torch.load(results_dir / "pinn_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Evaluate on training ξ values
    ecfg = cfg["evaluation"]
    train_results = evaluate_model(model, cfg, device, ecfg["xi_train_values"], "train")
    test_results = evaluate_model(model, cfg, device, ecfg["xi_test_values"], "test")

    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print("\n--- Training ξ values ---")
    for xi_val, res in train_results.items():
        print(f"  ξ = {xi_val:.2f}  |  MSE = {res['mse']:.4e}  |  Rel L² = {res['rel_l2']:.4e}")

    print("\n--- Generalisation (unseen ξ) ---")
    for xi_val, res in test_results.items():
        print(f"  ξ = {xi_val:.2f}  |  MSE = {res['mse']:.4e}  |  Rel L² = {res['rel_l2']:.4e}")

    # Aggregate metrics
    summary = {
        "train": {
            str(k): {"mse": v["mse"], "rel_l2": v["rel_l2"], "mse_vs_rk45": v["mse_vs_rk45"]}
            for k, v in train_results.items()
        },
        "test": {
            str(k): {"mse": v["mse"], "rel_l2": v["rel_l2"], "mse_vs_rk45": v["mse_vs_rk45"]}
            for k, v in test_results.items()
        },
    }
    summary_path = results_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[evaluate] Summary saved → {summary_path}")

    return {"train": train_results, "test": test_results, "summary": summary}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    evaluate()
