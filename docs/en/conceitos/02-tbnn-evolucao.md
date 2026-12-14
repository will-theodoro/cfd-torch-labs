# TBNN Evolution: From Pope (1975) to Wu (2018), UQ, and A Posteriori Validation
> Integrity bases, SO(3) equivariance, 47 invariants, differentiable realizability, uncertainty quantification, and RANS coupling

This guide complements the Fluid Mechanics conceptual guide and details the mathematical and computational formulation implemented in **`cfd-torch-labs`** for data-driven RANS turbulence closure modeling — from the seminal work of Ling, Kurzawski, and Templeton (2016) to modern post-2016 extensions.

## Pope's (1975) representation theorem and static O(3) equivariance

### 1.1 Why not predict $b_{ij}$ directly?

A naive neural network mapping $\nabla \bar{\mathbf{U}} \mapsto b_{ij}$ component by component **violates static orthogonal $O(3)$ equivariance**: rotating or reflecting the coordinate frame by a time-independent orthogonal matrix $Q \in O(3)$ ($Q^T Q = I, \dot{Q} = 0, \det Q = \pm 1$) yields physically inconsistent predictions.

To satisfy **Galilean invariance** ($\mathbf{x}^* = \mathbf{x} + \mathbf{V}_0 t$) and **static orthogonal $O(3)$ equivariance** by construction, a constitutive closure must satisfy:

$$b\!\left(Q S Q^T,\, Q R Q^T\right) = Q\, b(S, R)\, Q^T \qquad \forall Q \in O(3),\; \dot{Q} = 0.$$

> **Rigorous distinction — material objectivity ($Q(t)$) vs. static $O(3)$ equivariance:** Standard TBNNs parameterized by $(S, R)$ do **not** guarantee material objectivity (frame indifference under time-dependent rotations $Q = Q(t)$), because the rotation-rate tensor $R$ is **not objective**: $R^* = Q R Q^T + \dot{Q} Q^T$. Full objectivity in rotating frames requires explicitly coupling the frame rotation rate in the form $R + \Omega^{\text{frame}}$.

### 1.2 Pope's (1975) integrity basis

By the Cayley–Hamilton theorem in $\mathbb{R}^{3\times 3}$, any isotropic, symmetric, trace-free tensor function of a trace-free symmetric tensor $\hat{S}$ and an antisymmetric tensor $\hat{R}$ admits an exact finite expansion over **10 integrity-basis tensors** $T^{(1)}, \dots, T^{(10)}$ weighted by scalar coefficients depending solely on **5 scalar invariants** [G]:

$$b_{ij}(\hat{S}, \hat{R}) = \sum_{n=1}^{10} g^{(n)}(\lambda_1, \dots, \lambda_5)\, T^{(n)}_{ij}(\hat{S}, \hat{R}),$$

with the 5 independent scalar invariants:

$$\lambda_1 = \operatorname{tr}(\hat{S}^2) \ge 0, \qquad \lambda_2 = \operatorname{tr}(\hat{R}^2) \le 0, \qquad \lambda_3 = \operatorname{tr}(\hat{S}^3), \qquad \lambda_4 = \operatorname{tr}(\hat{R}^2 \hat{S}), \qquad \lambda_5 = \operatorname{tr}(\hat{R}^2 \hat{S}^2).$$

Because every $\lambda_k$ is a matrix trace, $\operatorname{tr}(Q A Q^T) = \operatorname{tr}(A)$ guarantees exact input invariance; and because every $T^{(n)}$ is a tensor polynomial in $\hat{S}, \hat{R}$, it satisfies $T^{(n)}(Q\hat{S}Q^T, Q\hat{R}Q^T) = Q T^{(n)}(\hat{S}, \hat{R}) Q^T$. The linear Boussinesq hypothesis is recovered as the special case $g^{(1)} = -C_\mu \approx -0.09$ and $g^{(2)} = \dots = g^{(10)} = 0$.

In `cfd-torch-labs`, all 5 invariants and 10 basis tensors are implemented in `src/physics/turbulence/pope_basis.py` and verified in `float64` to $< 10^{-11}$ equivariance error (`tests/physics/test_pope_basis.py`).

## Ling et al. (2016) classical TBNN and its limitations

### 2.1 Nondimensionalization and tensor merging layer

Ling, Kurzawski, and Templeton (2016) nondimensionalize strain and rotation rates using the turbulent time scale $\tau_t = k/\varepsilon$:

$$\hat{S} = \frac{k}{\varepsilon}\bar{S}, \qquad \hat{R} = \frac{k}{\varepsilon}\bar{R}.$$

An MLP maps normalized invariants to $g \in \mathbb{R}^{10}$, which is contracted with the 10 basis tensors in the final layer (`LingTBNN` in `src/models/turbulence/ling2016.py`).

### 2.2 Practical pathologies identified post-2016

Three well-documented issues drove the post-2016 evolution of TBNNs:

1. **Higher-order basis explosion ($T^{(7)}\dots T^{(10)}$):** when $\|\hat{S}\|_F$ becomes large near walls or low-$\varepsilon$ zones, 4th- and 5th-order tensor products blow up under random initialization, causing nearly 100% unrealizable predictions at epoch 1.
2. **Missing non-equilibrium physics:** $(\hat{S}, \hat{R})$ alone carry no explicit information about adverse pressure gradients ($\nabla p$) or turbulent transport ($\nabla k$).
3. **A posteriori ill-conditioning:** injecting the full $\hat{b}$ explicitly into a RANS momentum solver can amplify small anisotropy errors into large mean-velocity errors [L].

## Evolution 1: Wu, Xiao & Paterson (2018) — 47 invariants and implicit/explicit splitting

### 3.1 Norm-bounded scaling

To bound tensor magnitudes in $[0, 1)$ everywhere in the flow, Wu, Xiao, and Paterson (2018) replace $k/\varepsilon$ scaling with:

$$\hat{S} = \frac{\bar{S}}{\|\bar{S}\|_F + \varepsilon/k}, \qquad \hat{R} = \frac{\bar{R}}{\|\bar{R}\|_F + \varepsilon/k}.$$

Pressure and turbulent kinetic energy gradients are similarly nondimensionalized with consistent physical units:

$$\widehat{\nabla k} = \frac{\nabla k}{\|\nabla k\|_2 + \varepsilon/\sqrt{k}}, \qquad \widehat{\nabla p} = \frac{\nabla p}{\|\nabla p\|_2 + \rho \|(\bar{\mathbf{U}}\cdot\nabla)\bar{\mathbf{U}}\|_2}.$$

### 3.2 Antisymmetric gradient tensors $(A_p, A_k)$ and the 47-invariant integrity basis

To preserve exact equivariance under proper rotations $SO(3)$, each nondimensional polar vector $\mathbf{v} \in \{\widehat{\nabla p}, \widehat{\nabla k}\}$ is mapped to its skew-symmetric Levi-Civita dual:

$$(A_v)_{ij} = -\epsilon_{ijk} v_k \implies A_{Qv} = (\det Q)\, Q A_v Q^T \quad \forall Q \in O(3).$$

Because $\epsilon_{ijk}$ is a pseudotensor, $A_p$ and $A_k$ are **pseudotensors** (they flip sign under improper reflections with $\det Q = -1$), so strict equivariance under the full orthogonal group $O(3)$ requires tracking the parity of invariant products containing an odd number of $A_p$ or $A_k$ factors.

Applying Spencer's (1971) polynomial invariant theory to one trace-free symmetric tensor and three skew-symmetric tensors $\{\hat{S}, \hat{R}, A_p, A_k\}$ yields a **polynomial integrity basis of 47 scalar invariants** (with **functional Jacobian rank 11**, matching the 14 independent input degrees of freedom of $\{\hat{S}, \hat{R}, \nabla p, \nabla k\}$ minus 3 $SO(3)$ rotations, and $O(3)$ reflection parity of 27 even and 20 odd invariants):

* **2** pure $\hat{S}$ invariants: $\operatorname{tr}(S^2), \operatorname{tr}(S^3)$;
* **7** pure antisymmetric invariants of $\{\hat{R}, A_p, A_k\}$;
* **9** invariants coupling $\hat{S}$ with 1 antisymmetric tensor;
* **24** invariants coupling $\hat{S}$ with pairs of antisymmetric tensors;
* **5** invariants coupling $\hat{S}$ with all 3 antisymmetric tensors simultaneously.

In `src/physics/turbulence/wu2018_invariants.py`, all 47 traces are verified in `float64` for functional rank 11, $O(3)$ reflection parity (27 even / 20 odd), sample-wise linear independence, and exact $SO(3)$ invariance $< 10^{-11}$ (`tests/physics/test_wu2018_and_uq.py`, `tests/integration/test_audit_fixes.py`).

### 3.3 Implicit/explicit stabilization and Boussinesq anchoring

Splitting the linear basis term ($T^{(1)} = \hat{S}$) from the nonlinear terms allows the diffusive part to be treated **implicitly** via a non-negative effective eddy viscosity ($\nu_t^{\text{eff}} = \max(-g^{(1)}, 0) k^2/\varepsilon$ under `ling2016` or $\nu_t^{\text{eff}} = \max(-g^{(1)}, 0) k / (\|\bar{S}\|_F + \varepsilon/k)$ under `wu2018`), leaving the remainder $b^{\text{exp}} = \hat{b} - b^{\text{imp}}$ in the explicit source (preserving exact stress conservation $b^{\text{imp}} + b^{\text{exp}} = \hat{b}$ even in antidiffusive cells where $g^{(1)} > 0$):

$$\hat{b}_{ij} = \underbrace{-\frac{\nu_t^{\text{eff}}}{k}\bar{S}_{ij}}_{b^{\text{imp}} \text{ (implicit, } \nu_t^{\text{eff}} \ge 0\text{)}} + \underbrace{\left(\hat{b}_{ij} - b^{\text{imp}}_{ij}\right)}_{b^{\text{exp}} \text{ (explicit)}}.$$

In `ResidualTBNN` (`src/models/turbulence/wu2018_residual.py`), the output head is zero-initialized and added to the Boussinesq anchor $g^{\text{Bous}} = (-C_\mu, 0, \dots, 0)$, so optimization starts exactly from the physically stable Boussinesq equilibrium.

### 3.4 Optimal eddy viscosity $\nu_t^*$ and RANS conditioning (Wu, Xiao, Sun & Wang 2019)

Wu et al. (2019) showed that injecting explicit ML Reynolds stresses directly into the RANS momentum RHS can lead to severe ill-conditioning at moderate and high Reynolds numbers. Projecting the reference anisotropy $b_{\text{ref}}$ onto the strain-rate tensor $\bar{S}$ yields the **non-negative optimal eddy viscosity** (`compute_optimal_eddy_viscosity` in `src/physics/turbulence/kinematics.py`):

$$\nu_t^* = \max\!\left(-\frac{k\,\langle b_{\text{ref}}, \bar{S}\rangle_F}{\|\bar{S}\|_F^2},\, 0\right), \qquad b^{\text{opt-lin}} = -\frac{\nu_t^*}{k}\bar{S}, \qquad b^{\perp,*} = b_{\text{ref}} - b^{\text{opt-lin}}, \qquad \langle b^{\perp,*}, \bar{S}\rangle_F = 0.$$

The `Wu2019OptimalNutTBNN` architecture (`src/models/turbulence/wu2019_optimal_nut.py`) couples two $SO(3)$-equivariant heads: a strictly diffusive (`softplus`, $g^{(1)} \le 0$) head anchored at $-C_\mu$ for the implicit linear term $b^{\text{opt-lin}}$, and a Gram–Schmidt orthogonalized head for $b^\perp$ ($\langle b^\perp, \bar{S}\rangle_F < 10^{-12}$ in `float64`). Evaluated via `evaluate_wu2019_conditioning` under **3-seed Leave-Geometry-Out (`42, 123, 7`)** (trained on 4 McConkey et al. 2021/2024 flow families and tested on 73,755 unseen separated `periodic_hills` cells), `Wu2019OptimalNutTBNN` cuts $b^{\text{opt}}$ seed variance by 4.4× vs `ResidualTBNN` (`0.0582 ± 0.0015` vs `0.0731 ± 0.0066`), while the bootstrapped `DeepEnsembleTBNN` reduces global RMSE by **28.1% ± 0.6%** vs Boussinesq (**27.7% ± 0.6%** vs real $k$-$\omega$ SST `nut_rans`, `0.2756` $\to$ `0.1993 ± 0.0017`) with **68.4% / 83.5%** 5-DoF UQ coverage (`ECE = 0.078`) [M].

## Evolution 2: Differentiable realizability and uncertainty quantification (UQ)

### 4.1 Differentiable Lumley realizability penalty

Alongside post-hoc isotropic contraction ($b \leftarrow \alpha b$), realizability is enforced during training via differentiable eigenvalues (`torch.linalg.eigvalsh`) in `src/physics/turbulence/realizability.py`:

$$\mathcal{L}_{\text{real}}(b) = \frac{1}{N} \sum_{c=1}^{N} \sum_{\alpha=1}^{3} \left[ \operatorname{ReLU}\!\left(-\frac{1}{3} - \lambda_\alpha(b_c)\right)^2 + \operatorname{ReLU}\!\left(\lambda_\alpha(b_c) - \frac{2}{3}\right)^2 \right].$$

### 4.2 Deep Ensembles and equivariant heteroscedastic variance

To flag out-of-distribution Reynolds numbers or corner regions, `HeteroscedasticTBNN` and `DeepEnsembleTBNN` (`src/models/turbulence/uq_ensemble.py`) follow Lakshminarayanan et al. (2017) and Geneva & Zabaras (2019). Each ensemble member $m = 1, \dots, M$ predicts an equivariant mean $\mu^{(m)}_b$ and a **rotationally invariant** scalar log-variance $\log \sigma_m^2(\lambda)$, trained via Seitzer et al.'s (2022) **$\beta$-NLL**:

$$\mathcal{L}_{\beta\text{-NLL}} = \frac{1}{2}\, \operatorname{sg}(\sigma^2)^\beta \left( \ln \sigma^2 + \frac{\|b_{\text{ref}} - \mu_b\|_F^2}{9\sigma^2} \right).$$

By the law of total variance, predictive uncertainty decomposes into **epistemic** (ensemble disagreement) and **aleatoric** (data noise) components:

$$\bar{b} = \frac{1}{M}\sum_{m=1}^{M} \mu^{(m)}_b, \qquad \sigma_{\text{tot}}^2 = \underbrace{\frac{1}{M-1}\sum_{m=1}^{M} (\mu^{(m)}_b - \bar{b})^2}_{\sigma_{\text{epi}}^2 \text{ (Bessel)}} + \underbrace{\frac{1}{M}\sum_{m=1}^{M} \sigma_m^2}_{\sigma_{\text{alea}}^2}.$$

## Evolution 3: PyTorch a posteriori validation and OpenFOAM bridge

### 5.1 2D spectral square-duct secondary-flow RANS solver

To validate closures beyond *a priori* $b_{ij}$ RMSE, `src/solvers/duct_secondary_rans.py` solves the steady coupled longitudinal vorticity–streamfunction $(\Omega_x, \Psi)$ system directly in PyTorch over $(y, z) \in [-h, h]^2$:

$$\bar{V}\partial_y \Omega_x + \bar{W}\partial_z \Omega_x = \nabla_\perp \cdot (\nu_{\text{eff}} \nabla_\perp \Omega_x) + \partial_y\partial_z\left[2k(b_{22}-b_{33})\right] + (\partial_z^2 - \partial_y^2)(2k b_{23}),$$

$$\nabla_\perp^2 \Psi = -\Omega_x \quad (\Psi|_{\partial\Omega} = 0), \qquad \bar{V} = \partial_z \Psi, \qquad \bar{W} = -\partial_y \Psi.$$

Every *a posteriori* experiment explicitly declares one of three canonical coupling regimes:

* **`frozen-RANS`:** frozen base field $(\bar{U}, k, \varepsilon)$; one-way injection of a fixed $b_{ij}$ field to solve $(\Omega_x, \Psi)$ without iterative closure re-evaluation (the regime of the $96\times 96$ stretched-mesh McConkey/Pinelli DNS validation below and the one-way uniform-grid mode).
* **`semi-coupled`:** iterative two-way coupling of transverse momentum $(\bar{V}, \bar{W}, \Omega_x, \Psi)$ re-evaluating the TBNN on the evolving velocity gradient (`closure_fn` in the 2D uniform solver) while keeping streamwise velocity $\bar{U}(y, z)$ and turbulent scales $(k, \varepsilon)$ frozen.
* **`full-coupled-RANS`:** full 3D RANS system $(\bar{U}, \bar{V}, \bar{W}, P, k, \varepsilon/\omega)$ solved iteratively with $b_{ij}(\nabla \bar{\mathbf{U}})$ re-evaluated at every iteration (executed in OpenFOAM-11 via the companion `cfd-openfoam-tbnn` repository).

The Poisson equation is diagonalized exactly in $O(N^2 \log N)$ via a 2D Type-I Discrete Sine Transform (DST-I on uniform grids, residual $< 10^{-13}$ in `float64`) and via separable finite-volume eigendecomposition (`solve_poisson_stretched_2d` + exact variable-$\nu_{\text{eff}}$ viscous curl verified to $2.22\times 10^{-16}$) on wall-stretched grids. On real McConkey et al. (2021) square-duct DNS (**`frozen-RANS`** regime, wall-stretched $96\times 96$ mesh, 8.15:1 ratio, unseen leave-$Re$-out $Re = 2000$), the stretched-mesh solver driven by DNS $(b_{\text{ref}}, k_{\text{ref}})$ directly reproduces the real DNS secondary velocity field `u_ref` to **9.29%** rel-$L_2$ (**$r = 0.9986$**), while the bootstrapped 47-invariant `DeepEnsembleTBNN` reduces Frobenius RMSE by **66.7%** vs exact Boussinesq (`0.6320` $\to$ `0.2103`), reaches $R^2(b_{22}-b_{33}) = 0.6655$, achieves **76.6% / 93.9%** 5-DoF UQ coverage (`ECE = 0.054`), and recovers all 8 corner vortices with **$r = 0.8456$** velocity correlation (`66.92%` rel-$L_2$ vs `100%` Boussinesq) directly against real DNS `u_ref` [M]; for 3D *a posteriori* validation in the **`full-coupled-RANS`** regime, see the companion `cfd-openfoam-tbnn` repository.

### 5.2 Export to OpenFOAM, C++, and Rust

Trained checkpoints export cleanly via `scripts/openfoam/export_tbnn_openfoam.py` with zero Python runtime dependency:

* **TorchScript (`tbnn_openfoam.pt`):** self-contained module (including `fvc::grad(U)` transpose, invariants, and realizability projection) for `LibTorch` / `tbnnFoam`;
* **JSON ABI v1.1 (`tbnn_weights.json`):** portable weights, normalization statistics, ensemble/UQ metadata, and runtime contract for native **C++17** (`cfd-openfoam-tbnn`) and **Rust** (`cfd-kernels-rs`) inference engines.

## References

* **Banerjee, S., Krahl, R., Durst, F., & Zenger, C. (2007).** Presentation of anisotropy properties of turbulence, invariants versus eigenvalue approaches. *Journal of Turbulence*, 8, N32.
* **Geneva, N., & Zabaras, N. (2019).** Quantifying model form uncertainty in Reynolds-averaged turbulence models with Bayesian deep neural networks. *Journal of Computational Physics*, 383, 125–147.
* **Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017).** Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*, 30.
* **Ling, J., Kurzawski, A., & Templeton, J. (2016).** Reynolds averaged turbulence modelling using deep neural networks with embedded invariance. *Journal of Fluid Mechanics*, 807, 155–166.
* **Lumley, J. L. (1978).** Computational modeling of turbulent flows. *Advances in Applied Mechanics*, 18, 123–176.
* **McConkey, R., Yee, E., & Lien, F.-S. (2021).** A curated dataset for data-driven turbulence modelling. *Scientific Data*, 8, 255.
* **Pope, S. B. (1975).** A more general effective-viscosity hypothesis. *Journal of Fluid Mechanics*, 72(2), 331–340.
* **Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022).** On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks. *ICLR*.
* **Spencer, A. J. M. (1971).** Theory of invariants. In *Continuum Physics*, Vol. I (ed. A. C. Eringen), Academic Press, 239–353.
* **Wu, J.-L., Xiao, H., & Paterson, E. G. (2018).** Physics-informed machine learning approach for augmenting turbulence models: A comprehensive framework. *Physical Review Fluids*, 3(7), 074602.
* **Wu, J., Xiao, H., Sun, R., & Wang, Q. (2019).** Reynolds-averaged Navier–Stokes equations with explicit data-driven Reynolds stress closure can be ill-conditioned. *Journal of Fluid Mechanics*, 869, 553–586.
