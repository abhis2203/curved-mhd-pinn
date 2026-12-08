import os
import argparse
import yaml
import numpy as np
import torch

from curved_mhd_pinn.model import grad
from curved_mhd_pinn.solver import train_pinn
from curved_mhd_pinn.validation import solve_numerical_bvp
from curved_mhd_pinn.visualization import (
    LATEX_NAMES,
    plot_profile_comparison,
    plot_loss_history,
    plot_pointwise_error,
)

torch.set_default_dtype(torch.float64)


def main():
    parser = argparse.ArgumentParser(description="Run PINN parameter sweep and BVP validation.")
    parser.add_argument("--config", type=str, default="configs/default_params.yaml", help="Path to YAML config.")
    parser.add_argument("--param", type=str, default=None, help="Parameter key to sweep (e.g., M, K, k2).")
    parser.add_argument("--values", type=float, nargs="+", default=None, help="Values to sweep.")
    parser.add_argument("--dpi", type=int, default=600, help="Output figure DPI.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save output PNGs.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    sweep_param = args.param if args.param else cfg["sweep"]["param"]
    sweep_values = args.values if args.values else cfg["sweep"]["values"]
    chi_max = cfg["domain"]["chi_max"]
    adam_epochs = cfg["training"]["adam_epochs"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chi_np = np.linspace(0, chi_max, 400)
    chi_torch = torch.tensor(chi_np.reshape(-1, 1), dtype=torch.float64, device=device, requires_grad=True)

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "P"]

    results = []
    table_rows = []

    for idx, val in enumerate(sweep_values):
        print(f"\n[{idx + 1}/{len(sweep_values)}] Solving for {sweep_param} = {val} ...")
        current_params = cfg["physics"].copy()
        current_params[sweep_param] = float(val)

        model, history = train_pinn(
            current_params,
            chi_max=chi_max,
            n_colloc=cfg["domain"]["n_colloc"],
            cluster_power=cfg["domain"]["cluster_power"],
            layers=cfg["network"]["layers"],
            adam_epochs=adam_epochs,
            adam_lr=cfg["training"]["adam_lr"],
            scheduler_step=cfg["training"]["scheduler_step"],
            scheduler_gamma=cfg["training"]["scheduler_gamma"],
            lbfgs_steps=cfg["training"]["lbfgs_steps"],
            bc_weight=cfg["training"]["bc_weight"],
            phi_weight=cfg["training"]["phi_weight"],
            seed=cfg["network"]["seed"],
            device=device,
        )

        f_p, theta_p, phi_p = model(chi_torch)
        f1_p = grad(f_p, chi_torch)
        f2_p = grad(f1_p, chi_torch)
        theta1_p = grad(theta_p, chi_torch)

        f1_pinn = f1_p.detach().cpu().numpy().flatten()
        f2_pinn = f2_p.detach().cpu().numpy().flatten()
        theta_pinn = theta_p.detach().cpu().numpy().flatten()
        theta1_pinn = theta1_p.detach().cpu().numpy().flatten()
        phi_pinn = phi_p.detach().cpu().numpy().flatten()

        sol_bvp = solve_numerical_bvp(current_params, chi_max=chi_max)
        y_bvp = sol_bvp.sol(chi_np)
        f1_bvp, f2_bvp = y_bvp[1], y_bvp[2]
        theta_bvp, theta1_bvp, phi_bvp = y_bvp[4], y_bvp[5], y_bvp[6]

        K_val = current_params["K"]
        cf_pinn = f2_pinn[0] - f1_pinn[0] / K_val
        cf_bvp = f2_bvp[0] - f1_bvp[0] / K_val
        nu_pinn = -theta1_pinn[0]
        nu_bvp = -theta1_bvp[0]

        table_rows.append((val, f1_pinn[0], f1_bvp[0], cf_pinn, cf_bvp, nu_pinn, nu_bvp, phi_pinn[0], phi_bvp[0]))
        results.append({
            "val": val,
            "color": colors[idx % len(colors)],
            "marker": markers[idx % len(markers)],
            "f1_pinn": f1_pinn, "f1_bvp": f1_bvp,
            "theta_pinn": theta_pinn, "theta_bvp": theta_bvp,
            "phi_pinn": phi_pinn, "phi_bvp": phi_bvp,
            "history": history,
        })

    print("\n" + "=" * 105)
    print(f"  SUMMARY BENCHMARK TABLE FOR {sweep_param} (PINN vs. BVP)")
    print("=" * 105)
    print(f"{sweep_param:<8} | {'f\'(0) PINN':<11} {'f\'(0) BVP':<11} | {'Cf PINN':<11} {'Cf BVP':<11} | {'Nu PINN':<11} {'Nu BVP':<11} | {'phi(0) PINN':<11} {'phi(0) BVP'}")
    print("-" * 105)
    for r in table_rows:
        print(f"{r[0]:<8} | {r[1]:<11.6f} {r[2]:<11.6f} | {r[3]:<11.6f} {r[4]:<11.6f} | {r[5]:<11.6f} {r[6]:<11.6f} | {r[7]:<11.6f} {r[8]:<11.6f}")
    print("=" * 105 + "\n")

    param_label = LATEX_NAMES.get(sweep_param, sweep_param)
    out = lambda name: os.path.join(args.save_dir, name) if args.save_dir else None

    plot_profile_comparison(chi_np, results, sweep_param, "f1_pinn", "f1_bvp", rf"Effect of ${param_label}$ on Velocity Profile $f'(\chi)$", r"$f'(\chi)$", chi_max, args.dpi, out(f"velocity_{sweep_param}.png"))
    plot_profile_comparison(chi_np, results, sweep_param, "theta_pinn", "theta_bvp", rf"Effect of ${param_label}$ on Temperature Profile $\theta(\chi)$", r"$\theta(\chi)$", chi_max, args.dpi, out(f"temperature_{sweep_param}.png"))
    plot_profile_comparison(chi_np, results, sweep_param, "phi_pinn", "phi_bvp", rf"Effect of ${param_label}$ on Concentration Profile $\phi(\chi)$", r"$\phi(\chi)$", chi_max, args.dpi, out(f"concentration_{sweep_param}.png"))
    plot_loss_history(results, sweep_param, adam_epochs, args.dpi, out(f"loss_{sweep_param}.png"))
    plot_pointwise_error(chi_np, results, sweep_param, "f1_pinn", "f1_bvp", r"Velocity Pointwise Error $|f'_{PINN} - f'_{BVP}|$", chi_max, args.dpi, out(f"error_velocity_{sweep_param}.png"))
    plot_pointwise_error(chi_np, results, sweep_param, "theta_pinn", "theta_bvp", r"Temperature Pointwise Error $|\theta_{PINN} - \theta_{BVP}|$", chi_max, args.dpi, out(f"error_temperature_{sweep_param}.png"))
    plot_pointwise_error(chi_np, results, sweep_param, "phi_pinn", "phi_bvp", r"Concentration Pointwise Error $|\phi_{PINN} - \phi_{BVP}|$", chi_max, args.dpi, out(f"error_concentration_{sweep_param}.png"))


if __name__ == "__main__":
    main()
