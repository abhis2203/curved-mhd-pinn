"""Physics-Informed Neural Network (PINN) library for coupled MHD curved stretching sheet flow."""

from curved_mhd_pinn.model import CurvedMHDPINN, grad
from curved_mhd_pinn.physics import compute_residuals, compute_loss
from curved_mhd_pinn.solver import train_pinn
from curved_mhd_pinn.validation import solve_numerical_bvp
from curved_mhd_pinn.visualization import (
    plot_profile_comparison,
    plot_loss_history,
    plot_pointwise_error,
)

__version__ = "0.1.0"
