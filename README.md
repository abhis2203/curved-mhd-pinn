# curved-mhd-pinn

A PyTorch **Physics-Informed Neural Network (PINN)** library for solving coupled nonlinear boundary-layer ODEs governing magnetohydrodynamic (MHD) fluid flow, heat transfer, and homogeneous–heterogeneous chemical reactions over a curved stretching sheet.

## Governing System

Using similarity transformations along a curved sheet of dimensionless curvature $K$:

- **Momentum (4th-order):**
  $$f^{iv} + \frac{2}{K+\chi}f''' - \frac{1}{(K+\chi)^2}f'' + \frac{1}{(K+\chi)^3}f' + \frac{K}{K+\chi}(ff''' - f'f'') + \frac{K}{(K+\chi)^2}(ff'' - (f')^2) - \frac{K}{(K+\chi)^3}ff' - M\left(f'' + \frac{f'}{K+\chi}\right) = 0$$

- **Energy:**
  $$\theta'' + \frac{1}{K+\chi}\theta' + \frac{K}{K+\chi}\Pr f \theta' + \Pr Ec \left(f'' + \frac{f'}{K+\chi}\right)^2 + (A^* f' + B^* \theta) = 0$$

- **Concentration:**
  $$\frac{1}{Sc}\left(\phi'' + \frac{1}{K+\chi}\phi'\right) + \frac{K}{K+\chi}f\phi' - k_1 \phi(1 - \phi)^2 = 0$$

Subject to velocity slip ($\lambda_1$), isothermal wall ($\theta(0)=1$), and surface catalytic reaction ($\phi'(0) = k_2 \phi(0)$) boundary conditions.

## Installation

```bash
git clone [https://github.com/abhis2203/curved-mhd-pinn.git](https://github.com/abhis2203/curved-mhd-pinn.git)
cd curved-mhd-pinn
pip install -e .
```

## Quickstart

### 1. Python Library Usage
```python
from curved_mhd_pinn import train_pinn, solve_numerical_bvp

params = {
    "M": 2.0, "Pr": 6.2, "k1": 0.2, "k2": 0.2, "K": 10.0,
    "Sc": 5.0, "A_star": 0.2, "B_star": 0.2, "lambda_1": 0.2, "Ec": 0.1
}

model, history = train_pinn(params, chi_max=6.0)
bvp_sol = solve_numerical_bvp(params, chi_max=6.0)
```

### 2. Command-Line Parameter Sweeps
```bash
python scripts/run_sweep.py --param M --values 1.0 2.0 3.0 --save-dir results/M_sweep
```
