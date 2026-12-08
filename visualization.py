import os
import numpy as np
import matplotlib.pyplot as plt

LATEX_NAMES = {
    "M": "M",
    "K": "K",
    "Pr": "Pr",
    "Ec": "Ec",
    "Sc": "Sc",
    "k1": "k_1",
    "k2": "k_2",
    "A_star": "A^*",
    "B_star": "B^*",
    "lambda_1": r"\lambda_1",
}


def plot_profile_comparison(chi_np, results, sweep_param, pinn_key, bvp_key, title, ylabel, chi_max=6.0, dpi=600, save_path=None):
    """Plots BVP (solid curves) vs. PINN (markers) for a parameter sweep."""
    param_label = LATEX_NAMES.get(sweep_param, sweep_param)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=dpi)
    for res in results:
        v, c, m = res["val"], res["color"], res["marker"]
        ax.plot(chi_np, res[bvp_key], color=c, linestyle="-", lw=2.2, label=rf"${param_label} = {v}$ (BVP)")
        ax.plot(
            chi_np[::12], res[pinn_key][::12], color=c, marker=m,
            linestyle="None", ms=5.5, fillstyle="none", markeredgewidth=1.5,
            label=rf"${param_label} = {v}$ (PINN)"
        )
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(r"$\chi$", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(0, chi_max)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9.5, ncol=2, frameon=True)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi)
    plt.show()


def plot_loss_history(results, sweep_param, adam_epochs=4000, dpi=600, save_path=None):
    """Plots total and ODE residual MSE across Adam and L-BFGS iterations."""
    param_label = LATEX_NAMES.get(sweep_param, sweep_param)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=dpi)
    for res in results:
        v, c = res["val"], res["color"]
        iters = np.arange(1, len(res["history"]["total"]) + 1)
        ax.semilogy(iters, res["history"]["total"], color=c, lw=1.8, label=rf"Total Loss (${param_label}={v}$)")
        ax.semilogy(iters, res["history"]["ode"], color=c, lw=1.2, linestyle="--", alpha=0.8, label=rf"ODE Loss (${param_label}={v}$)")
    ax.axvline(x=adam_epochs, color="k", linestyle=":", lw=1.5, label="Adam -> L-BFGS Switch")
    ax.set_title("Training Convergence: Iteration vs. Loss", fontsize=13)
    ax.set_xlabel("Training Iteration (Adam Epochs + L-BFGS Steps)", fontsize=11)
    ax.set_ylabel("Mean Squared Error (Log Scale)", fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2, frameon=True)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi)
    plt.show()


def plot_pointwise_error(chi_np, results, sweep_param, pinn_key, bvp_key, title, chi_max=6.0, dpi=600, save_path=None):
    """Plots pointwise absolute error |PINN - BVP| on a semi-log scale."""
    param_label = LATEX_NAMES.get(sweep_param, sweep_param)
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=dpi)
    for res in results:
        v, c = res["val"], res["color"]
        abs_err = np.abs(res[pinn_key] - res[bvp_key]) + 1e-16
        ax.semilogy(chi_np, abs_err, color=c, lw=1.8, label=rf"${param_label} = {v}$")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(r"$\chi$", fontsize=12)
    ax.set_ylabel("Absolute Error", fontsize=12)
    ax.set_xlim(0, chi_max)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=10, frameon=True)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi)
    plt.show()
