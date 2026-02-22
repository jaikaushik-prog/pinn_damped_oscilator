"""
Training loop for the PINN damped harmonic oscillator.

Two-phase strategy:
    1. Adam optimiser with cosine-annealing LR schedule
    2. L-BFGS refinement for final convergence

Features:
    - Sobol collocation point resampling
    - Adaptive loss weighting
    - Early stopping
    - Full training history logging
    - Checkpoint saving
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.optim as optim
from tqdm import trange

from src.model import PINN
from src.pinn_loss import AdaptiveLossWeights, pinn_loss
from src.utils import get_device, ic_sample, load_config, set_seed, sobol_sample


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(config_path: str = "config.yaml") -> Dict:
    """
    Execute full two-phase PINN training and return training history.

    Returns
    -------
    history : dict
        Keys: epoch, loss_total, loss_pde, loss_ic, loss_x0, loss_v0,
              lambda_pde, lambda_ic
    """
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device()
    print(f"[train] device = {device}")

    # --- Unpack config ---
    dom = cfg["domain"]
    ic = cfg["initial_conditions"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    z_range = (dom["z_min"], dom["z_max"])
    xi_range = (dom["xi_min"], dom["xi_max"])

    # --- Instantiate model & loss weights ---
    model = PINN(
        hidden_layers=mcfg["hidden_layers"],
        neurons=mcfg["neurons_per_layer"],
        activation=mcfg["activation"],
        use_residual=mcfg["use_residual"],
    ).to(device)

    weights = AdaptiveLossWeights(
        lambda_pde=tcfg["lambda_pde"],
        lambda_ic=tcfg["lambda_ic"],
    ).to(device)

    print(f"[train] Model parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"[train] Weight parameters: {sum(p.numel() for p in weights.parameters()):,}")

    # --- History ---
    history: Dict[str, List] = {
        "epoch": [],
        "loss_total": [],
        "loss_pde": [],
        "loss_ic": [],
        "loss_x0": [],
        "loss_v0": [],
        "lambda_pde": [],
        "lambda_ic": [],
    }

    # ===================================================================
    # Phase 1: Adam
    # ===================================================================
    all_params = list(model.parameters()) + list(weights.parameters())
    optimizer = optim.Adam(all_params, lr=float(tcfg["adam_lr"]))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tcfg["scheduler_T_max"], eta_min=1e-6
    )

    best_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    best_weights_state = None

    # Initial collocation & IC samples
    z_coll, xi_coll = sobol_sample(
        tcfg["n_collocation"], z_range, xi_range, device, seed=cfg["seed"]
    )
    z_ic, xi_ic = ic_sample(tcfg["n_ic"], xi_range, device)

    t0 = time.time()
    pbar = trange(1, tcfg["adam_epochs"] + 1, desc="Adam")
    for epoch in pbar:
        # --- Resample collocation points periodically ---
        if epoch > 1 and epoch % tcfg["resample_every"] == 0:
            z_coll, xi_coll = sobol_sample(
                tcfg["n_collocation"], z_range, xi_range, device,
                seed=cfg["seed"] + epoch,
            )
            z_ic, xi_ic = ic_sample(tcfg["n_ic"], xi_range, device)

        optimizer.zero_grad()
        loss, comp = pinn_loss(
            model, z_coll, xi_coll, z_ic, xi_ic, weights,
            x0=ic["x0"], v0=ic["v0"],
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

        # --- Logging ---
        if epoch % tcfg["log_every"] == 0 or epoch == 1:
            for k in history:
                if k == "epoch":
                    history[k].append(epoch)
                else:
                    history[k].append(comp[k])
            pbar.set_postfix(
                L=f"{comp['loss_total']:.2e}",
                pde=f"{comp['loss_pde']:.2e}",
                ic=f"{comp['loss_ic']:.2e}",
            )

        # --- Early stopping ---
        if comp["loss_total"] < best_loss - tcfg["early_stopping_min_delta"]:
            best_loss = comp["loss_total"]
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_weights_state = {k: v.clone() for k, v in weights.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= tcfg["early_stopping_patience"]:
            print(f"\n[train] Early stopping at epoch {epoch}")
            break

    adam_time = time.time() - t0
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        weights.load_state_dict(best_weights_state)
    print(f"[train] Adam phase complete in {adam_time:.1f}s  |  best loss = {best_loss:.4e}")

    # ===================================================================
    # Phase 2: L-BFGS refinement
    # ===================================================================
    lbfgs_optimizer = optim.LBFGS(
        list(model.parameters()),
        lr=tcfg["lbfgs_lr"],
        max_iter=tcfg["lbfgs_max_iter"],
        history_size=50,
        # removed line_search_fn="strong_wolfe" due to PyTorch `no_grad` bug with PINNs
    )

    # Freeze adaptive weights during L-BFGS (use final Adam values)
    for p in weights.parameters():
        p.requires_grad_(False)

    print("[train] Starting L-BFGS refinement …")
    t1 = time.time()
    for epoch in range(1, tcfg["lbfgs_epochs"] + 1):
        def closure():
            with torch.enable_grad():
                lbfgs_optimizer.zero_grad()
                loss, _ = pinn_loss(
                    model, z_coll, xi_coll, z_ic, xi_ic, weights,
                    x0=ic["x0"], v0=ic["v0"],
                )
                loss.backward()
                return loss

        lbfgs_optimizer.step(closure)

        if epoch % 50 == 0 or epoch == 1:
            _, comp = pinn_loss(
                model, z_coll, xi_coll, z_ic, xi_ic, weights,
                x0=ic["x0"], v0=ic["v0"],
            )
            history["epoch"].append(tcfg["adam_epochs"] + epoch)
            for k in comp:
                if k in history:
                    history[k].append(comp[k])
            print(
                f"  L-BFGS [{epoch}/{tcfg['lbfgs_epochs']}]  "
                f"L={comp['loss_total']:.4e}  pde={comp['loss_pde']:.4e}  ic={comp['loss_ic']:.4e}"
            )

    lbfgs_time = time.time() - t1
    print(f"[train] L-BFGS phase complete in {lbfgs_time:.1f}s")

    # ===================================================================
    # Save
    # ===================================================================
    results_dir = Path(cfg["plotting"]["save_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = results_dir / "pinn_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "weights_state_dict": weights.state_dict(),
            "config": cfg,
            "history": history,
        },
        ckpt_path,
    )
    print(f"[train] Checkpoint saved → {ckpt_path}")

    # Save history as JSON for easy access
    history_path = results_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[train] History saved   → {history_path}")

    return history


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train()
