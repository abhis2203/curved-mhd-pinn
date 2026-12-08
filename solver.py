import time
import numpy as np
import torch
from curved_mhd_pinn.model import CurvedMHDPINN
from curved_mhd_pinn.physics import compute_loss

torch.set_default_dtype(torch.float64)


def train_pinn(
    params,
    chi_max=6.0,
    n_colloc=250,
    cluster_power=2.0,
    layers=(1, 64, 64, 64, 64, 3),
    adam_epochs=4000,
    adam_lr=1e-3,
    scheduler_step=1500,
    scheduler_gamma=0.5,
    lbfgs_steps=800,
    bc_weight=20.0,
    phi_weight=5.0,
    seed=42,
    device=None,
):
    """Trains CurvedMHDPINN using two-stage Adam + L-BFGS optimization."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.time()

    model = CurvedMHDPINN(layers=tuple(layers)).to(device)

    s = torch.linspace(0, 1, n_colloc, device=device).view(-1, 1)
    chi_colloc = (chi_max * (s ** cluster_power)).requires_grad_(True)
    chi_0 = torch.tensor([[0.0]], device=device, requires_grad=True)
    chi_inf = torch.tensor([[chi_max]], device=device, requires_grad=True)

    history = {"total": [], "ode": [], "bc": [], "adam_epochs": adam_epochs}

    optimizer_adam = torch.optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer_adam, step_size=scheduler_step, gamma=scheduler_gamma
    )

    for _ in range(adam_epochs):
        optimizer_adam.zero_grad()
        loss, l_ode, l_bc = compute_loss(
            model, chi_colloc, chi_0, chi_inf, params, bc_weight=bc_weight, phi_weight=phi_weight
        )
        loss.backward()
        optimizer_adam.step()
        scheduler.step()

        history["total"].append(loss.item())
        history["ode"].append(l_ode)
        history["bc"].append(l_bc)

    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        max_iter=lbfgs_steps,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        history_size=100,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        loss, l_ode, l_bc = compute_loss(
            model, chi_colloc, chi_0, chi_inf, params, bc_weight=bc_weight, phi_weight=phi_weight
        )
        loss.backward()
        history["total"].append(loss.item())
        history["ode"].append(l_ode)
        history["bc"].append(l_bc)
        return loss

    optimizer_lbfgs.step(closure)
    final_loss, _, _ = compute_loss(
        model, chi_colloc, chi_0, chi_inf, params, bc_weight=bc_weight, phi_weight=phi_weight
    )
    elapsed = time.time() - t_start
    print(f"Finished in {elapsed:.1f}s | Final Loss: {final_loss.item():.3e}")
    return model, history
