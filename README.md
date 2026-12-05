# CFD Torch Labs

A laboratory for **Computational Fluid Dynamics (CFD)** experiments using **PyTorch** and **Physics-Informed Neural Networks (PINNs)**.

This project currently solves the 2D steady-state incompressible Navier-Stokes equations for the classic **Lid-Driven Cavity** benchmark ($Re = 100$).

---

## Project Structure

```text
cfd-torch-labs/
├── configs/
│   └── default.yaml          # Physical parameters, architecture, and hyperparameters
├── data/
│   ├── raw/                  # Raw simulation data (git-ignored)
│   └── processed/            # Preprocessed tensors (git-ignored)
├── outputs/
│   ├── checkpoints/          # Saved model weights (git-ignored)
│   └── figures/              # Generated velocity fields and plots
├── src/
│   ├── data/
│   │   └── dataset.py        # Collocation and boundary point sampling
│   ├── models/
│   │   └── pinn.py           # Neural network architecture (CFDNet with Tanh)
│   ├── physics/
│   │   └── navier_stokes.py  # PDE residuals via automatic differentiation
│   └── utils/
│       └── visualization.py  # Flow field visualization utilities
├── eval.py                   # Evaluation and inference script
├── train.py                  # Main training loop
└── requirements.txt          # Project dependencies
```

---

## Physical Formulation

The model learns the continuous mapping $(x, y) \mapsto (u, v, p)$ over the domain $[0, 1] \times [0, 1]$ by minimizing the residuals of the incompressible Navier-Stokes equations ($\rho = 1$):

* **Continuity:** $\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$
* **$x$-Momentum:** $u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + \frac{\partial p}{\partial x} - \nu \nabla^2 u = 0$
* **$y$-Momentum:** $u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + \frac{\partial p}{\partial y} - \nu \nabla^2 v = 0$

### Boundary Conditions (Lid-Driven Cavity)
* **Top lid ($y = 1$):** $u = 1,\; v = 0$
* **Stationary walls ($x = 0$, $x = 1$, $y = 0$):** no-slip condition ($u = 0,\; v = 0$)
* **Pressure reference:** $p(0, 0) = 0$

---

## Prerequisites & Installation (Conda)

1. **Clone the repository:**
   ```bash
   git clone git@github.com:will-theodoro/cfd-torch-labs.git
   cd cfd-torch-labs
   ```

2. **Create and activate a virtual environment (Conda or venv):**
   ```bash
   conda create -n torch-projects python=3.11
   conda activate torch-projects
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(For GPU acceleration, install the PyTorch build matching your CUDA version from the official PyTorch website.)*

---

## Usage (Conda)

### Training
Run the PINN training loop for the Lid-Driven Cavity problem:

```bash
python train.py
```

The script automatically detects GPU (`cuda`) availability or falls back to `cpu`. Upon completion, the velocity magnitude plot is saved to:

```text
outputs/figures/cavity_velocity.png
```

### Evaluation
```bash
python eval.py
```

## Prerequisites & Installation (uv)

This project uses [uv](https://docs.astral.sh/uv/) for fast Python environment and dependency management.

1. **Clone the repository:**
   ```bash
   git clone git@github.com:will-theodoro/cfd-torch-labs.git
   cd cfd-torch-labs
   ```

2. **Create the virtual environment and install dependencies:**
   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```
   *(If you use a `pyproject.toml` file, you can simply run `uv sync`. For GPU acceleration, install the PyTorch build matching your CUDA version from the official PyTorch website.)*

---

## Usage (uv)

### Training
Run the PINN training loop for the Lid-Driven Cavity problem using `uv run` (no manual environment activation required):

```bash
uv run python train.py
```

The script automatically detects GPU (`cuda`) availability or falls back to `cpu`. Upon completion, the velocity magnitude plot is saved to:

```text
outputs/figures/cavity_velocity.png
```

### Evaluation
```bash
uv run python eval.py
```

---

## Roadmap

- [ ] Load hyperparameters dynamically from `configs/default.yaml`
- [ ] Add a second-stage `L-BFGS` optimizer after `Adam`
- [ ] Save and load model checkpoints (`outputs/checkpoints/`)
- [ ] Benchmark predictions against reference solutions (e.g., Ghia et al., 1982)
- [ ] Extend to transient flows and Neural Operators (FNO)