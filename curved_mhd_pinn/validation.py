import numpy as np
from scipy.integrate import solve_bvp


def solve_numerical_bvp(params, chi_max=6.0, n_mesh=400):
    """Solves the 8-ODE coupled system using SciPy's BVP solver as ground truth."""
    K, M, Pr, Ec = params["K"], params["M"], params["Pr"], params["Ec"]
    A_star, B_star, Sc = params["A_star"], params["B_star"], params["Sc"]
    k1, k2, lam1 = params["k1"], params["k2"], params["lambda_1"]

    def ode_system(chi, y):
        f, f1, f2, f3, theta, theta1, phi, phi1 = y
        denom = K + chi

        f4 = (
            -(2.0 * f3) / denom
            + f2 / (denom ** 2)
            - f1 / (denom ** 3)
            - (K / denom) * (f * f3 - f1 * f2)
            - (K / (denom ** 2)) * (f * f2 - f1 ** 2)
            + (K / (denom ** 3)) * (f * f1)
            + M * (f2 + f1 / denom)
        )
        theta2 = (
            -(theta1 / denom)
            - (K / denom) * Pr * f * theta1
            - Pr * Ec * ((f2 + f1 / denom) ** 2)
            - (A_star * f1 + B_star * theta)
        )
        phi2 = (
            -(phi1 / denom)
            - Sc * (K / denom) * f * phi1
            + Sc * k1 * phi * ((1.0 - phi) ** 2)
        )
        return np.vstack([f1, f2, f3, f4, theta1, theta2, phi1, phi2])

    def boundary_conditions(ya, yb):
        return np.array([
            ya[0] - 0.0,
            ya[1] - (1.0 + lam1 * (ya[2] - ya[1] / K)),
            ya[4] - 1.0,
            ya[7] - k2 * ya[6],
            yb[1] - 0.0,
            yb[2] - 0.0,
            yb[4] - 0.0,
            yb[6] - 1.0,
        ])

    chi_init = np.linspace(0, chi_max, n_mesh)
    y_init = np.zeros((8, n_mesh))
    y_init[0] = 1.0 - np.exp(-chi_init)
    y_init[1] = np.exp(-chi_init)
    y_init[2] = -np.exp(-chi_init)
    y_init[3] = np.exp(-chi_init)
    y_init[4] = np.exp(-2.0 * chi_init)
    y_init[5] = -2.0 * np.exp(-2.0 * chi_init)
    y_init[6] = 1.0 - 0.5 * np.exp(-2.0 * chi_init)
    y_init[7] = np.exp(-2.0 * chi_init)

    sol = solve_bvp(ode_system, boundary_conditions, chi_init, y_init, tol=1e-8, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(f"BVP solver failed: {sol.message}")
    return sol
