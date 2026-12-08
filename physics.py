import torch
from curved_mhd_pinn.model import grad


def compute_residuals(model, chi, params):
    """Evaluates ODE residuals for momentum (f), energy (theta), and concentration (phi)."""
    K, M, Pr, Ec = params["K"], params["M"], params["Pr"], params["Ec"]
    A_star, B_star, Sc, k1 = params["A_star"], params["B_star"], params["Sc"], params["k1"]

    f, theta, phi = model(chi)

    f_1 = grad(f, chi)
    f_2 = grad(f_1, chi)
    f_3 = grad(f_2, chi)
    f_4 = grad(f_3, chi)

    theta_1 = grad(theta, chi)
    theta_2 = grad(theta_1, chi)

    phi_1 = grad(phi, chi)
    phi_2 = grad(phi_1, chi)

    denom = K + chi

    res_f = (
        f_4
        + (2.0 * f_3) / denom
        - f_2 / (denom ** 2)
        + f_1 / (denom ** 3)
        + (K / denom) * (f * f_3 - f_1 * f_2)
        + (K / (denom ** 2)) * (f * f_2 - f_1 ** 2)
        - (K / (denom ** 3)) * (f * f_1)
        - M * (f_2 + f_1 / denom)
    )

    res_theta = (
        (theta_2 + theta_1 / denom)
        + (K / denom) * Pr * f * theta_1
        + Pr * Ec * ((f_2 + f_1 / denom) ** 2)
        + (A_star * f_1 + B_star * theta)
    )

    res_phi = (
        (1.0 / Sc) * (phi_2 + phi_1 / denom)
        + (K / denom) * f * phi_1
        - k1 * phi * ((1.0 - phi) ** 2)
    )

    return res_f, res_theta, res_phi


def compute_loss(model, chi_colloc, chi_0, chi_inf, params, bc_weight=20.0, phi_weight=5.0):
    """Computes total physics-informed loss with balanced concentration weighting."""
    K, lam1, k2 = params["K"], params["lambda_1"], params["k2"]

    res_f, res_theta, res_phi = compute_residuals(model, chi_colloc, params)
    loss_ode = (
        torch.mean(res_f ** 2)
        + torch.mean(res_theta ** 2)
        + phi_weight * torch.mean(res_phi ** 2)
    )

    f0, theta0, phi0 = model(chi_0)
    f0_1 = grad(f0, chi_0)
    f0_2 = grad(f0_1, chi_0)
    phi0_1 = grad(phi0, chi_0)

    loss_bc0 = (
        (f0 - 0.0) ** 2
        + (f0_1 - (1.0 + lam1 * (f0_2 - f0_1 / K))) ** 2
        + (theta0 - 1.0) ** 2
        + phi_weight * ((phi0_1 - k2 * phi0) ** 2)
    )

    finf, thetainf, phiinf = model(chi_inf)
    finf_1 = grad(finf, chi_inf)
    finf_2 = grad(finf_1, chi_inf)

    loss_bc_inf = (
        (finf_1 - 0.0) ** 2
        + (finf_2 - 0.0) ** 2
        + (thetainf - 0.0) ** 2
        + phi_weight * ((phiinf - 1.0) ** 2)
    )

    bc_total = loss_bc0.squeeze() + loss_bc_inf.squeeze()
    total_loss = loss_ode + bc_weight * bc_total
    return total_loss, loss_ode.item(), bc_total.item()
