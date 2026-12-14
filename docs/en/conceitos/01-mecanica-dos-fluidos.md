# Fluid Mechanics Concepts for the Project
> From incompressible flow to the anisotropy tensor: concepts, terms, derived formulas, and how each quantity is determined

This text brings together, in dependency order, the fluid mechanics concepts, terms, and formulas assumed by the project. The goal is that someone without a turbulence background can read it from start to finish and understand **why** the TBNN exists and **what** it predicts. Every key formula is derived from a more basic principle, and every symbol is defined where it appears, along with its dimensions and how it is obtained.

Reading conventions:

* [G]: general textbook knowledge (Pope, *Turbulent Flows*; Kundu and Cohen, *Fluid Mechanics*; Versteeg and Malalasekera, *An Introduction to Computational Fluid Dynamics*). The derivations were written for this text and **were not checked line by line** against those books; the reader should treat them as a starting point.
* [M]: measured from the project data in this session (files in `02_dados_dns_les/processed/`).
* [L]: read in a consulted source (paper or webpage), but not reproduced.
* Dimensions are given in terms of length $L$, time $T$, and mass $M$.
* The text on the TBNN itself (invariants, tensor basis, training) will come in a separate document; here we go up to the anisotropy tensor, which is the method's target.

## The continuum and flow kinematics

### 1.1 Fluid particle and velocity field

A fluid is made of molecules, but the scales of engineering interest are much larger than intermolecular distances. We therefore adopt the **continuum hypothesis**: we imagine a *fluid particle*, a volume small enough to be treated as a point, yet large enough to contain many molecules so that quantities like velocity and pressure are well defined. We describe the flow by **fields**: functions of position $\mathbf{x} = (x_1, x_2, x_3)$ and time $t$.

* $\mathbf{U}(\mathbf{x}, t)$ with components $U_i$ is the **velocity**, dimension $LT^{-1}$.
* $p(\mathbf{x}, t)$ is the **pressure**, dimension $ML^{-1}T^{-2}$.
* $\rho$ is the **density** (dimension $ML^{-3}$); for water or low-speed air it is constant, and the flow is called **incompressible**.
* $\mu$ is the **dynamic viscosity** ($ML^{-1}T^{-1}$) and $\nu = \mu/\rho$ is the **kinematic viscosity** ($L^2T^{-1}$).

**Index notation.** A repeated index in a term implies summation over $1, 2, 3$ (Einstein summation convention): $A_i B_i = A_1 B_1 + A_2 B_2 + A_3 B_3$. The Kronecker delta $\delta_{ij}$ equals $1$ if $i = j$ and $0$ otherwise. We write $\partial_j$ for $\partial/\partial x_j$. Thus, $\partial_i U_i$ is the divergence of velocity and $\partial_j \partial_j U_i$ is the Laplacian of $U_i$.

### 1.2 Material derivative

If a quantity $\phi(\mathbf{x}, t)$ is measured by an observer following a fluid particle, its position changes as $\mathrm{d}\mathbf{x}/\mathrm{d}t = \mathbf{U}$. By the chain rule,

$$\frac{\mathrm{D}\phi}{\mathrm{D}t} = \frac{\partial \phi}{\partial t} + \frac{\partial \phi}{\partial x_j}\frac{\mathrm{d}x_j}{\mathrm{d}t} = \partial_t \phi + U_j \partial_j \phi.$$

The first term is the local rate of change in time, and the second is **convection**: the particle moves to a location where $\phi$ is different. The acceleration of a particle is $\mathrm{D}U_i/\mathrm{D}t = \partial_t U_i + U_j \partial_j U_i$. The term $U_j \partial_j U_i$ **is nonlinear** (velocity multiplying its own gradient), and this nonlinearity is the origin of turbulence and of the closure problem.

### 1.3 Velocity gradient, strain rate, and rotation

The **velocity gradient** is the second-order tensor $\partial_j U_i$ (9 components). It describes how velocity changes from one point to a neighboring point. Any matrix can be written uniquely as the sum of a symmetric part and an antisymmetric part: $A = \frac{1}{2}(A + A^T) + \frac{1}{2}(A - A^T)$. Applying this to $\partial_j U_i$:

$$\partial_j U_i = S_{ij} + R_{ij}, \qquad S_{ij} = \frac{1}{2}(\partial_j U_i + \partial_i U_j), \qquad R_{ij} = \frac{1}{2}(\partial_j U_i - \partial_i U_j).$$

* $S_{ij}$ is the **strain-rate tensor** (symmetric). It measures how a fluid element stretches or shears, dimension $T^{-1}$. Its trace $S_{ii} = \partial_i U_i$ is the volumetric dilation rate; in incompressible flow it is zero.
* $R_{ij}$ is the **rotation-rate tensor** (antisymmetric, dimension $T^{-1}$). It measures the rigid-body rotation of the element.

**Relation to vorticity.** Vorticity is $\boldsymbol{\omega} = \nabla \times \mathbf{U}$, i.e., $\omega_k = \epsilon_{kij} \partial_i U_j$, where $\epsilon_{kij}$ is the Levi-Civita symbol. For example, $R_{12} = \frac{1}{2}(\partial_2 U_1 - \partial_1 U_2) = -\frac{1}{2}\omega_3$. Generalizing,

$$R_{ij} = -\frac{1}{2}\epsilon_{ijk}\omega_k.$$

Two useful results follow immediately. First, $R_{ij} R_{ij} = \frac{1}{2}|\boldsymbol{\omega}|^2$ (since $\epsilon_{ijk}\epsilon_{ijl} = 2\delta_{kl}$), and because $R$ is antisymmetric, $\operatorname{tr}(R^2) = R_{ij} R_{ji} = -R_{ij} R_{ij} = -\frac{1}{2}|\boldsymbol{\omega}|^2 \le 0$. Second, $\operatorname{tr}(S^2) = S_{ij} S_{ij} \ge 0$. These two signs explain why the TBNN invariants have definite signs.

> **Project convention.** Throughout the code (`grad_u[..., i, j]`) and in the Kaggle dataset, $\text{gradU}_{ij} = \partial_j U_i$, the convention of Pope and Ling. OpenFOAM's `fvc::grad` returns $\partial_i U_j$ (transposed), so `from_openfoam_grad` and `src/io/openfoam.py` transpose it explicitly.

## Conservation of mass and momentum

### 2.1 Mass: the continuity equation

Consider a fixed control volume $V$ with boundary $\partial V$ and outward normal $\mathbf{n}$. The mass inside $V$ is $\int_V \rho\,\mathrm{d}V$. It changes only through the flux across the surface:

$$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \rho\,\mathrm{d}V = -\oint_{\partial V} \rho U_j n_j\,\mathrm{d}A.$$

The **divergence theorem** (Gauss) converts the surface integral into a volume integral: $\oint \rho U_j n_j\,\mathrm{d}A = \int_V \partial_j(\rho U_j)\,\mathrm{d}V$. Since $V$ is arbitrary, the integrand vanishes:

$$\partial_t \rho + \partial_j(\rho U_j) = 0.$$

With constant $\rho$, this reduces to the **incompressibility condition**:

$$\partial_i U_i = 0 \iff \operatorname{tr} S = 0.$$

Physically, the volume of a fluid particle does not change. This condition holds instantaneously and also for the mean field, which will be used later.

### 2.2 Momentum: from Newton's law to Cauchy's equations

Newton's second law for a particle of mass $\rho\,\mathrm{d}V$ states that mass times acceleration equals the sum of forces. There are two types of force:

* **Body forces** (e.g., gravity or the imposed pressure gradient driving flow in a periodic duct): $f_i$ per unit mass.
* **Surface forces**, exerted by surrounding fluid on the particle's boundary.

To describe surface forces we introduce the **stress tensor** $\sigma_{ij}$, defined so that the force per unit area acting on a surface with normal $\mathbf{n}$ has $i$-component $\sigma_{ij} n_j$. Dimension: pressure. (Angular momentum balance on an infinitesimal element shows that $\sigma_{ij} = \sigma_{ji}$ [G].)

Applying momentum balance to a material volume of fluid and using the divergence theorem to convert surface integrals to volume integrals yields, for any arbitrary volume,

$$\rho \frac{\mathrm{D}U_i}{\mathrm{D}t} = \partial_j \sigma_{ij} + \rho f_i.$$

This is **Cauchy's equation**. It holds for any continuum; we still need a constitutive law specifying $\sigma_{ij}$ for the fluid.

### 2.3 Newtonian fluid and the Navier–Stokes equations

In a fluid at rest, stress is isotropic: $\sigma_{ij} = -p\delta_{ij}$, where $p$ is pressure. In motion, a **viscous stress** $\tau_{ij}$ arises to oppose deformation:

$$\sigma_{ij} = -p\delta_{ij} + \tau_{ij}.$$

The **Newtonian model** postulates that $\tau_{ij}$ depends linearly and isotropically on the velocity gradient, with no viscous stress under rigid-body rotation (which produces no deformation). This is only compatible with $\tau_{ij}$ proportional to $S_{ij}$. In the incompressible case, with $S_{kk} = 0$:

$$\tau_{ij} = 2\mu S_{ij}.$$

Substituting and using $\partial_j S_{ij} = \frac{1}{2}(\partial_j \partial_j U_i + \partial_i \partial_j U_j) = \frac{1}{2}\partial_j \partial_j U_i$ (the last term vanishes by incompressibility):

$$\partial_j \sigma_{ij} = -\partial_i p + \mu \partial_j \partial_j U_i.$$

Dividing Cauchy's equation by $\rho$, we obtain the **incompressible Navier–Stokes equations**:

$$\partial_i U_i = 0, \qquad \partial_t U_i + U_j \partial_j U_i = -\frac{1}{\rho}\partial_i p + \nu \partial_j \partial_j U_i + f_i.$$

Reading the terms: the left-hand side is acceleration (local change plus convection); on the right are the pressure gradient, viscous diffusion of momentum, and body force. There are 4 equations for 4 unknowns ($U_1, U_2, U_3, p$). Pressure has no evolution equation of its own: it adjusts instantaneously so that $\partial_i U_i = 0$ is satisfied.

## Nondimensionalization, Reynolds number, and duct scales

### 3.1 The Reynolds number as a ratio of effects

Choose a characteristic velocity $U_0$ and length $L_0$, and define dimensionless variables $x_i^* = x_i/L_0$, $U_i^* = U_i/U_0$, $t^* = t U_0/L_0$, $p^* = p/(\rho U_0^2)$. Substituting into Navier–Stokes (without body force) and dividing by $U_0^2/L_0$:

$$\partial_{t^*} U_i^* + U_j^* \partial_j^* U_i^* = -\partial_i^* p^* + \frac{1}{Re}\partial_j^* \partial_j^* U_i^*, \qquad Re = \frac{U_0 L_0}{\nu}.$$

The **Reynolds number** $Re$ is therefore the ratio of inertial effects ($U_0^2/L_0$) to viscous effects ($\nu U_0/L_0^2$). Low $Re$: viscosity damps perturbations and the flow is **laminar**. High $Re$: nonlinearity dominates and the flow becomes **turbulent**, with chaotic fluctuations across many scales. For a duct, transition occurs around $Re_b \sim 2000\text{–}3000$ [G]; the project uses clearly turbulent cases.

### 3.2 Hydraulic diameter and bulk velocity

For an arbitrary cross-section, the **hydraulic diameter** is

$$D_h = \frac{4A}{P},$$

where $A$ is the cross-sectional area and $P$ is the wetted perimeter. The definition ensures $D_h = D$ for a circular pipe ($4 \cdot \pi D^2/4 / \pi D = D$). For a square duct of side $2h$ ($A = 4h^2, P = 8h$): $D_h = 2h$.

The **bulk velocity** is the volumetric flow rate per unit area:

$$U_b = \frac{1}{A}\int_A \bar{U}_x\,\mathrm{d}A.$$

The **bulk Reynolds number** is $Re_b = U_b D_h / \nu$. Caution: the literature defines $Re$ differently across papers. Pirozzoli et al. use $Re_b = 2h U_b / \nu$ [L]; the Kaggle dataset uses half-width $H$ and $U_b$ [L], meaning $Re_{\text{Kaggle}} = H U_b / \nu = Re_b / 2$ under that convention. **The correspondence with $Re_b$ in Ling et al. (2016), of 3500 and 2000, has not been verified in this project**; one must check each source's definition before comparing numbers.

### 3.3 Force balance and friction velocity

In a long periodic duct, the flow is **fully developed**: no mean statistic varies in the streamwise direction $x$. Integrating the streamwise mean momentum equation over the cross-section and applying the divergence theorem, the convective and turbulent terms vanish at the walls (no-slip), leaving a balance between pressure force and wall friction:

$$\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right) A = \bar{\tau}_w P,$$

where $\bar{\tau}_w$ is the **perimeter-averaged wall shear stress** (force per unit area). We define the **friction velocity**

$$u_\tau = \sqrt{\frac{\bar{\tau}_w}{\rho}} \implies u_\tau^2 = \frac{1}{\rho}\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right)\frac{A}{P} = \frac{D_h}{4\rho}\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right).$$

$u_\tau$ is not an actual fluid velocity; it is a velocity scale (dimension $LT^{-1}$) expressing wall stress as a speed. For the square duct, $A/P = h/2$ and $u_\tau^2 = \frac{h}{2\rho}(-\mathrm{d}\bar{p}/\mathrm{d}x)$.

The **friction Reynolds number** is

$$Re_\tau = \frac{u_\tau h}{\nu}.$$

It measures the ratio of half-width to the viscous length scale $\delta_\nu = \nu/u_\tau$: a duct with $Re_\tau = 1000$ spans 1000 viscous lengths from wall to center. It is the natural parameter for comparing wall-bounded flows because near-wall structure scales with $\delta_\nu$.

## Turbulence and statistical averaging

### 4.1 What is turbulence

Turbulent flows are three-dimensional, unsteady, and contain eddies spanning a wide range of sizes. The field $U_i(\mathbf{x}, t)$ varies irregularly, yet its **statistics** (means, variances) are reproducible. Two practical facts: (i) turbulence mixes far more effectively than molecular diffusion, greatly increasing wall friction and heat/mass transfer; (ii) resolving all details is expensive, so we work with averages.

### 4.2 Reynolds decomposition

Each quantity is split into a mean plus a fluctuation:

$$U_i = \bar{U}_i + u'_i, \qquad p = \bar{p} + p', \qquad \text{with } \overline{u'_i} = 0.$$

The overbar can denote an **ensemble average** (over many realizations of the same experiment) or a **time average** (in a statistically stationary flow, where the two coincide under the ergodic hypothesis [G]). The project's DNS and LES use averages in time and along the homogeneous duct direction. The averaging rules used below are:

$$\bar{\bar{f}} = \bar{f}, \qquad \overline{f'} = 0, \qquad \overline{fg} = \bar{f}\bar{g} + \overline{f'g'}, \qquad \overline{\partial_j f} = \partial_j \bar{f}.$$

The third rule is the crux of the problem: the average of a product is **not** the product of the averages; the covariance of fluctuations $\overline{f'g'}$ remains.

### 4.3 Turbulent kinetic energy

The **turbulent kinetic energy** per unit mass is

$$k = \frac{1}{2}\overline{u'_i u'_i} = \frac{1}{2}\left(\overline{u_1^{\prime 2}} + \overline{u_2^{\prime 2}} + \overline{u_3^{\prime 2}}\right), \qquad [k] = L^2 T^{-2}.$$

It is half the sum of the velocity variances. It measures fluctuation intensity and is a central variable in RANS models.

### 4.4 Energy cascade, dissipation, and Kolmogorov scales

Large scales (size $\ell$ of the order of the geometry) extract energy from the mean flow, and nonlinear interactions transfer it to progressively smaller scales (the **cascade**) until viscosity converts it into heat. The **dissipation rate** is

$$\varepsilon = 2\nu \overline{s'_{ij} s'_{ij}}, \qquad s'_{ij} = \frac{1}{2}(\partial_j u'_i + \partial_i u'_j), \qquad [\varepsilon] = L^2 T^{-3}.$$

In statistically steady flow at intermediate scales, $\varepsilon$ is also the rate at which the cascade transfers energy, controlled by the large scales alone: $\varepsilon \sim u^3/\ell$.

**Kolmogorov scales.** At the smallest scale, viscosity and dissipation rate are the only relevant parameters. By dimensional analysis, we seek a length $\eta = \nu^a \varepsilon^b$. With $[\nu] = L^2 T^{-1}$ and $[\varepsilon] = L^2 T^{-3}$:

$$L:\; 2a + 2b = 1, \qquad T:\; -a - 3b = 0 \implies b = -\frac{1}{4},\; a = \frac{3}{4}.$$

Proceeding analogously for time and velocity:

$$\eta = \left(\frac{\nu^3}{\varepsilon}\right)^{1/4}, \qquad \tau_\eta = \left(\frac{\nu}{\varepsilon}\right)^{1/2}, \qquad u_\eta = (\nu \varepsilon)^{1/4}.$$

Using $\varepsilon \sim U^3/L$ for the large scale $L$, the ratio of largest to smallest scale is $L/\eta \sim Re^{3/4}$. A 3D grid resolving $\eta$ requires $N \sim (L/\eta)^3 \sim Re^{9/4}$ points—the origin of the prohibitive cost of DNS at high $Re$ (§10).

**Turbulent time scale.** The ratio $\tau_t = k/\varepsilon$ ($[T]$) is the eddy turnover time. The TBNN nondimensionalizes $S$ and $R$ by $\tau_t$ (see the TBNN document).

**Pseudo-dissipation.** The $k$ equation (§5.3) involves $\tilde{\varepsilon} = \nu \overline{\partial_j u'_i \partial_j u'_i}$, which differs from $\varepsilon$ by a divergence term and equals it in homogeneous turbulence [G]. Models use one or the other; in this text, treat them as the same quantity.

## Mean equations (RANS) and the closure problem

### 5.1 Derivation of the Reynolds equations

Substitute $U_i = \bar{U}_i + u'_i$ and $p = \bar{p} + p'$ into Navier–Stokes and average. By linearity, linear terms keep the same form and continuity becomes $\partial_i \bar{U}_i = 0$ (hence also $\partial_i u'_i = 0$). Only the convective term changes, via the product rule:

$$\overline{U_j \partial_j U_i} = \bar{U}_j \partial_j \bar{U}_i + \overline{u'_j \partial_j u'_i} = \bar{U}_j \partial_j \bar{U}_i + \partial_j \overline{u'_i u'_j},$$

where the last step uses $\partial_j u'_j = 0$. In statistically steady flow without body forces, the **Reynolds-Averaged Navier–Stokes (RANS) equations** are:

$$\bar{U}_j \partial_j \bar{U}_i = -\frac{1}{\rho}\partial_i \bar{p} + \nu \partial_j \partial_j \bar{U}_i - \partial_j \overline{u'_i u'_j}.$$

Compared to Navier–Stokes, the only difference is $-\partial_j \overline{u'_i u'_j}$, which acts as an additional force on the mean flow.

### 5.2 The Reynolds stress tensor and its properties

The **Reynolds stress tensor** is the symmetric second-order tensor

$$\overline{u'_i u'_j}, \qquad \left[\overline{u'_i u'_j}\right] = L^2 T^{-2}.$$

In this text it is always written explicitly as $\overline{u'_i u'_j}$ to avoid confusion with the rotation-rate tensor $R_{ij}$ from §1.3. In the project code, the rotation matrix is called `R` and the Reynolds stress tensor is stored in `reynolds_stress`.

Properties of the Reynolds stress tensor:

1. **Symmetric:** $\overline{u'_i u'_j} = \overline{u'_j u'_i}$ (6 independent components).
2. **Trace:** $\overline{u'_i u'_i} = 2k$.
3. **Positive semidefinite:** for any constant vector $\mathbf{a}$, $a_i a_j \overline{u'_i u'_j} = \overline{(\mathbf{a}\cdot \mathbf{u}')^2} \ge 0$, as the average of a square. Thus all eigenvalues of $\overline{u'_i u'_j}$ are non-negative. This is **realizability** (§8.2).

Sign convention: $-\rho \overline{u'_i u'_j}$ is the additional stress exerted by fluctuations on the mean flow, hence the name "stress." The typical turbulent shear stress is $-\rho \overline{u'_1 u'_2}$, which dominates friction away from the wall.

### 5.3 The closure problem and the $k$ equation

The RANS system has 4 equations (continuity plus 3 momentum equations) for $\bar{U}_i$ and $\bar{p}$ (4 unknowns) **plus** 6 new unknowns, the components of $\overline{u'_i u'_j}$. This is the **closure problem**: the system is unclosed. One can derive transport equations for $\overline{u'_i u'_j}$, but they introduce higher-order correlations ($\overline{u'u'u'}$, etc.) endlessly. One must **model** $\overline{u'_i u'_j}$ in terms of the mean field.

An exact equation that will be useful is the $k$ equation. Subtract RANS from Navier–Stokes to get the fluctuation equation:

$$\partial_t u'_i + \bar{U}_j \partial_j u'_i + u'_j \partial_j \bar{U}_i + \partial_j\left(u'_i u'_j - \overline{u'_i u'_j}\right) = -\frac{1}{\rho}\partial_i p' + \nu \partial_j \partial_j u'_i.$$

Multiply by $u'_i$ and average (steady mean flow). In order, the terms become:

$$\bar{U}_j \partial_j k = \underbrace{-\overline{u'_i u'_j}\,\partial_j \bar{U}_i}_{P_k} - \partial_j\underbrace{\left(\frac{1}{2}\overline{u'_i u'_i u'_j} + \frac{1}{\rho}\overline{p' u'_j} - \nu \partial_j k\right)}_{\text{transport}} - \tilde{\varepsilon}.$$

* $\bar{U}_j \partial_j k$: convection of $k$ by the mean flow.
* $P_k = -\overline{u'_i u'_j}\,\partial_j \bar{U}_i = -\overline{u'_i u'_j}\,\bar{S}_{ij}$ is **production**: the rate at which the mean flow transfers energy to fluctuations. Symmetry of $\overline{u'_i u'_j}$ lets us replace $\partial_j \bar{U}_i$ with its symmetric part $\bar{S}_{ij}$ (rotation $\bar{R}_{ij}$ does not contribute).
* The transport term combines turbulent transport, pressure diffusion, and viscous diffusion.
* $\tilde{\varepsilon}$ is dissipation (pseudo-dissipation, §4.4).

Production $P_k$ matters for *a posteriori* coupling: when a TBNN closure imposes an anisotropy $a_{ij} = 2k b_{ij}$, the corresponding consistent production is $P_k = -a_{ij}\partial_j \bar{U}_i$, which must be supplied to the $k$ and $\varepsilon/\omega$ equations in the C++ OpenFOAM plugin (`cfd-openfoam-tbnn`).

## The wall: shear stress, wall units, and the log law

### 6.1 Stress balance in a channel and total shear stress

Before moving to the duct, consider a fully developed plane channel (width $2h$, $y$ normal to the walls) to understand the wall's role. The streamwise RANS equation with $\bar{U} = \bar{U}(y)$ and $\bar{V} = 0$ reduces to

$$0 = -\frac{1}{\rho}\frac{\mathrm{d}\bar{p}}{\mathrm{d}x} + \frac{\mathrm{d}}{\mathrm{d}y}\left(\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'}\right).$$

Integrating in $y$ from the wall ($y = 0$), where $\overline{u'v'} = 0$ (no-slip) and $\nu\,\mathrm{d}\bar{U}/\mathrm{d}y = \tau_w/\rho = u_\tau^2$:

$$\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'} = u_\tau^2 + \frac{1}{\rho}\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\,y.$$

At the symmetry plane ($y = h$) the left-hand side is zero, giving $\mathrm{d}\bar{p}/\mathrm{d}x = -\rho u_\tau^2 / h$. Therefore,

$$\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'} = u_\tau^2\left(1 - \frac{y}{h}\right).$$

**Total shear stress** (viscous plus turbulent) decreases linearly from wall to centerline. Near the wall ($y \ll h$) it is nearly constant and equal to $u_\tau^2$.

### 6.2 Wall units

Velocity and wall distance are nondimensionalized with $u_\tau$ and $\nu$:

$$U^+ = \frac{\bar{U}}{u_\tau}, \qquad y^+ = \frac{y u_\tau}{\nu}.$$

$y^+$ is the wall distance measured in viscous lengths $\delta_\nu = \nu/u_\tau$, and acts as a local Reynolds number: $y^+ = (y)(u_\tau)/\nu$. Near the wall, $U^+(y^+)$ is nearly identical across all wall-bounded flows (**universality**), enabling the law of the wall.

### 6.3 Viscous sublayer and log-law region

**Viscous sublayer** ($y^+ \lesssim 5$). Fluctuations are damped and $\overline{u'v'} \approx 0$. The total stress equation gives $\nu\,\mathrm{d}\bar{U}/\mathrm{d}y = u_\tau^2$, hence $\bar{U} = u_\tau^2 y/\nu$ and

$$U^+ = y^+.$$

**Log-law region** ($y^+ \gtrsim 30$ and $y \ll h$). Far enough from the wall, viscous stress is negligible and $-\overline{u'v'} \approx u_\tau^2$. Introducing Prandtl's **mixing length**: by analogy with kinetic theory, turbulent transport acts like an eddy viscosity $\nu_t = \ell^2 |\mathrm{d}\bar{U}/\mathrm{d}y|$, with $\ell = \kappa y$ (energy-containing eddy size grows linearly with wall distance) and $\kappa$ the **von Kármán constant**. Then

$$u_\tau^2 = \nu_t \frac{\mathrm{d}\bar{U}}{\mathrm{d}y} = \kappa^2 y^2 \left(\frac{\mathrm{d}\bar{U}}{\mathrm{d}y}\right)^2 \implies \frac{\mathrm{d}\bar{U}}{\mathrm{d}y} = \frac{u_\tau}{\kappa y}.$$

Integrating gives $\bar{U} = \frac{u_\tau}{\kappa}\ln y + \text{const}$, or in wall units,

$$U^+ = \frac{1}{\kappa}\ln y^+ + B.$$

Typical values $\kappa \approx 0.41$ and $B \approx 5$ (to $5.2$) come from experiments and DNS [G]; **they were not verified against this project's data**. Between the two regions lies the **buffer layer** ($5 \lesssim y^+ \lesssim 30$), where neither law holds.

### 6.4 Mesh consequence

For a RANS model to resolve the viscous sublayer, the first grid point must lie at $y^+ \lesssim 1$. Otherwise, a **wall function** is used to impose the log law as a boundary condition. This choice affects all near-wall quantities, including the inputs fed to the TBNN.

## Linear modeling: Boussinesq and the $k$-$\varepsilon$ model

### 7.1 The Boussinesq hypothesis

The idea comes from analogy: in laminar flow, viscous stress is $\tau_{ij} = 2\mu S_{ij}$. Why not assume turbulent stresses are likewise proportional to mean strain rate? We set the **deviatoric** part of $\overline{u'_i u'_j}$ proportional to $\bar{S}_{ij}$ via an **eddy viscosity** $\nu_t$:

$$\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij} - 2\nu_t \bar{S}_{ij}.$$

The $\frac{2}{3}k\delta_{ij}$ term ensures the correct trace ($\overline{u'_i u'_i} = 2k$, since $\bar{S}_{ii} = 0$) and represents the isotropic part. Unlike molecular viscosity, $\nu_t$ is not a fluid property, but a **flow property** that varies in space.

### 7.2 Dimensions of $\nu_t$ and the $k$-$\varepsilon$ model

Since $[\nu_t] = L^2 T^{-1}$ and the model variables are $k$ ($L^2 T^{-2}$) and $\varepsilon$ ($L^2 T^{-3}$), the unique dimensionally consistent combination is

$$\nu_t = C_\mu \frac{k^2}{\varepsilon}, \qquad C_\mu = 0.09.$$

(Check: $L^4 T^{-4} / L^2 T^{-3} = L^2 T^{-1}$.) The $k$-$\varepsilon$ model closes the system by solving two transport equations, one for $k$ and one for $\varepsilon$:

$$\frac{\mathrm{D}k}{\mathrm{D}t} = \partial_j\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right)\partial_j k\right] + P_k - \varepsilon,$$

$$\frac{\mathrm{D}\varepsilon}{\mathrm{D}t} = \partial_j\left[\left(\nu + \frac{\nu_t}{\sigma_\varepsilon}\right)\partial_j \varepsilon\right] + C_{\varepsilon 1}\frac{\varepsilon}{k} P_k - C_{\varepsilon 2}\frac{\varepsilon^2}{k}.$$

The $k$ equation is that of §5.3 with transport modeled as diffusion with $\nu_t/\sigma_k$ and Boussinesq production $P_k = 2\nu_t \bar{S}_{ij} \bar{S}_{ij}$. The $\varepsilon$ equation is not derived from first principles: it is constructed by analogy with calibrated constants ($C_{\varepsilon 1} \approx 1.44, C_{\varepsilon 2} \approx 1.92, \sigma_k = 1, \sigma_\varepsilon \approx 1.3$ [G]). The $k$-$\omega$ model uses specific dissipation rate $\omega$ with $\varepsilon = C_\mu k \omega$; Menter's $k$-$\omega$ SST blends $k$-$\omega$ near the wall with $k$-$\varepsilon$ away from it. The Kaggle dataset uses $k$-$\omega$ SST for the duct.

### 7.3 What the hypothesis cannot capture

Boussinesq has two structural limitations. First, it **aligns** the Reynolds stress tensor with the strain-rate tensor: every deviatoric component is proportional to $\bar{S}_{ij}$ (in particular, shear stress appears only where shear strain exists). Second, it **cannot distinguish normal stresses**: differences between $\overline{u^{\prime 2}}$, $\overline{v^{\prime 2}}$, and $\overline{w^{\prime 2}}$ arise only if $\bar{S}_{11}, \bar{S}_{22}, \bar{S}_{33}$ differ. In a straight, fully developed duct, those components vanish. This failure is the focus of the remainder of the text.

## Anisotropy, realizability, and the barycentric map

### 8.1 Anisotropy tensor

We split the Reynolds stress tensor into its isotropic and anisotropic parts:

$$a_{ij} = \overline{u'_i u'_j} - \frac{2}{3}k\delta_{ij}, \qquad b_{ij} = \frac{a_{ij}}{2k} = \frac{\overline{u'_i u'_j}}{2k} - \frac{1}{3}\delta_{ij}.$$

$a_{ij}$ has dimensions $L^2 T^{-2}$; **$b_{ij}$ is dimensionless** and is the TBNN target. Since $\overline{u'_i u'_i} = 2k$, we have $b_{ii} = 1 - 1 = 0$: $b$ is **traceless and symmetric**, giving 5 independent components.

**Interpretation.** If fluctuations are isotropic ($\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij}$), then $b = 0$. If all energy lies in one direction (fluctuations only in $x$, the "one-component" state), $\overline{u'_i u'_j} = \operatorname{diag}(2k, 0, 0)$ and $b = \operatorname{diag}(\frac{2}{3}, -\frac{1}{3}, -\frac{1}{3})$. If equally split across two directions ("two-component"), $\overline{u'_i u'_j} = \operatorname{diag}(k, k, 0)$ and $b = \operatorname{diag}(\frac{1}{6}, \frac{1}{6}, -\frac{1}{3})$.

**Boussinesq in terms of $b$.** Dividing the hypothesis by $2k$ and subtracting $\frac{1}{3}\delta_{ij}$:

$$b_{ij} = -\frac{\nu_t}{k}\bar{S}_{ij} = -C_\mu \frac{k}{\varepsilon}\bar{S}_{ij}.$$

In words: Boussinesq predicts that $b$ is proportional to $\bar{S}$, with coefficient $-C_\mu \approx -0.09$ when $\bar{S}$ is nondimensionalized by $k/\varepsilon$. It is the special case where the TBNN keeps only the first basis tensor with a constant coefficient.

### 8.2 Realizability

As shown in §5.2, $\overline{u'_i u'_j}$ is positive semidefinite. The eigenvalues of $\overline{u'_i u'_j} = 2k\left(b_{ij} + \frac{1}{3}\delta_{ij}\right)$ are $2k(\lambda_\alpha + \frac{1}{3})$, where $\lambda_\alpha$ are the eigenvalues of $b$ ($\alpha = 1, 2, 3$). Requiring non-negativity gives

$$\lambda_\alpha \ge -\frac{1}{3}.$$

Since $\lambda_1 + \lambda_2 + \lambda_3 = 0$, the largest eigenvalue satisfies $\lambda_{\max} = -\lambda_2 - \lambda_3 \le \frac{2}{3}$. The **realizability conditions** are therefore:

$$-\frac{1}{3} \le \lambda_\alpha(b) \le \frac{2}{3}.$$

A model violating this predicts a "negative variance," which is unphysical and often destabilizes the solver. Across the 16 Kaggle duct cases, the DNS truth satisfies the criterion everywhere: **0 of 147,456 non-realizable points (tolerance $10^{-6}$)** [M].

### 8.3 The barycentric map

Order the eigenvalues as $\lambda_1 \ge \lambda_2 \ge \lambda_3$ (summing to zero). The realizable set is a triangle whose vertices are the three limiting states above. To represent an anisotropy state as a point in the triangle, we write $\boldsymbol{\lambda}$ as a convex combination of the vertices:

$$\boldsymbol{\lambda} = C_{1c}\boldsymbol{\lambda}^{1c} + C_{2c}\boldsymbol{\lambda}^{2c} + C_{3c}\boldsymbol{\lambda}^{3c}, \qquad \boldsymbol{\lambda}^{1c} = \left(\frac{2}{3}, -\frac{1}{3}, -\frac{1}{3}\right),\; \boldsymbol{\lambda}^{2c} = \left(\frac{1}{6}, \frac{1}{6}, -\frac{1}{3}\right),\; \boldsymbol{\lambda}^{3c} = (0, 0, 0),$$

with $C_{1c} + C_{2c} + C_{3c} = 1$. Expanding the three components:

$$\lambda_1 = \frac{2}{3}C_{1c} + \frac{1}{6}C_{2c}, \qquad \lambda_2 = -\frac{1}{3}C_{1c} + \frac{1}{6}C_{2c}, \qquad \lambda_3 = -\frac{1}{3}C_{1c} - \frac{1}{3}C_{2c}.$$

Subtracting and using $C_{3c} = 1 - C_{1c} - C_{2c}$ yields

$$C_{1c} = \lambda_1 - \lambda_2, \qquad C_{2c} = 2(\lambda_2 - \lambda_3), \qquad C_{3c} = 3\lambda_3 + 1.$$

Vertex interpretation: $(C_{1c}, C_{2c}, C_{3c}) = (1, 0, 0)$ is one-component turbulence, $(0, 1, 0)$ is two-component, and $(0, 0, 1)$ is isotropic. This map is used to visualize, point by point, how anisotropic the turbulence is and whether a prediction falls outside the triangle.

## The square duct and secondary flow

### 9.1 Flow and geometry

The project benchmark is fully developed turbulent flow in a straight square duct of side $2h$. Let $x$ be the streamwise direction and $(y, z)$ the cross-sectional directions. The primary velocity $\bar{U} \equiv \bar{U}_x(y, z)$ is much larger than the transverse components $\bar{V}, \bar{W}$. The cross-section has reflection symmetry in $y$, in $z$, and under $y \leftrightarrow z$ exchange (order 8). In the Kaggle dataset, the 16 cases have 9216 cross-sectional points ($96 \times 96$ grid), $Re$ from 1100 to 3500 [M], with labels from the DNS of Pinelli et al.

### 9.2 Prandtl's secondary flow of the second kind

In a circular pipe, the mean flow has only an axial component. In a square duct, experiments and DNS reveal a **cross-sectional circulation** with eight vortices, two in each corner, transporting fluid from the core toward the corners. Its magnitude is on the order of **1% to 2% of the bulk velocity** (Pirozzoli et al. [L]). Prandtl termed secondary flow driven by **turbulence itself** "of the second kind," in contrast to the first kind driven by streamline curvature, which does not exist in a straight duct.

### 9.3 Derivation: where secondary flow comes from

In a fully developed duct, $\partial_x = 0$ for all mean statistics. Write the RANS equations for the transverse components $\bar{V}(y, z)$ and $\bar{W}(y, z)$, with $\nabla_\perp^2 = \partial_y^2 + \partial_z^2$:

$$\bar{V}\partial_y \bar{V} + \bar{W}\partial_z \bar{V} = -\frac{1}{\rho}\partial_y \bar{p} + \nu \nabla_\perp^2 \bar{V} - \partial_y \overline{v^{\prime 2}} - \partial_z \overline{v'w'},$$

$$\bar{V}\partial_y \bar{W} + \bar{W}\partial_z \bar{W} = -\frac{1}{\rho}\partial_z \bar{p} + \nu \nabla_\perp^2 \bar{W} - \partial_y \overline{v'w'} - \partial_z \overline{w^{\prime 2}}.$$

Define the **streamwise vorticity** $\Omega = \partial_y \bar{W} - \partial_z \bar{V}$. To eliminate pressure, differentiate the second equation with respect to $y$, the first with respect to $z$, and subtract. On the left-hand side, using $\partial_y \bar{V} + \partial_z \bar{W} = 0$ (continuity), the remaining terms simplify to $\bar{V}\partial_y \Omega + \bar{W}\partial_z \Omega$. On the right-hand side, we are left with:

$$\bar{V}\partial_y \Omega + \bar{W}\partial_z \Omega = \nu \nabla_\perp^2 \Omega + \underbrace{\partial_y \partial_z\left(\overline{v^{\prime 2}} - \overline{w^{\prime 2}}\right) + \left(\partial_z^2 - \partial_y^2\right)\overline{v'w'}}_{\text{turbulent source}}.$$

This is the **streamwise vorticity equation**. Its left-hand side is convection of $\Omega$ by the secondary flow, the first term on the right is viscous diffusion, and the last two form the **turbulent source**: streamwise vorticity is generated by the transverse normal-stress difference $\overline{v^{\prime 2}} - \overline{w^{\prime 2}}$ and the cross-sectional shear stress $\overline{v'w'}$. That is, the source is the **anisotropy** of the Reynolds stress tensor in the cross-sectional plane.

### 9.4 Why Boussinesq cannot generate secondary flow

Substitute Boussinesq. For the transverse components, $\overline{v^{\prime 2}} = \frac{2}{3}k - 2\nu_t \partial_y \bar{V}$, $\overline{w^{\prime 2}} = \frac{2}{3}k - 2\nu_t \partial_z \bar{W}$, and $\overline{v'w'} = -\nu_t(\partial_z \bar{V} + \partial_y \bar{W})$. The isotropic part $\frac{2}{3}k$ **cancels** in the normal-stress difference, and all remaining terms are proportional to the transverse velocities themselves:

$$\overline{v^{\prime 2}} - \overline{w^{\prime 2}} = -2\nu_t(\partial_y \bar{V} - \partial_z \bar{W}), \qquad \overline{v'w'} = -\nu_t(\partial_z \bar{V} + \partial_y \bar{W}).$$

Hence, with $\bar{V} = \bar{W} = 0$, **every source term vanishes**, and the zero-circulation solution satisfies the model equations. The source is not driven by the axial flow; it only reacts to an already existing secondary flow. That is why linear eddy-viscosity models ($k$-$\varepsilon$, $k$-$\omega$ SST) predict unidirectional flow in the duct. The dataset paper notes this: the linear eddy-viscosity model fails to accurately predict the secondary corner vortices (McConkey et al. 2021 [L]).

Real anisotropy, by contrast, is **generated by turbulence near walls and corners**: close to a wall, wall-normal fluctuations are damped, creating differences between $\overline{v^{\prime 2}}$ and $\overline{w^{\prime 2}}$ even without secondary flow. That is the source the TBNN must reproduce.

### 9.5 Evidence in the project data [M]

For the Kaggle $Re = 3500$ case (9216 points), DNS labels ($b_{ij}$ from `b_ref`) were compared against Boussinesq predictions, $b = -C_\mu \bar{S}\,k/\varepsilon$ with $C_\mu = 0.09$ and the dataset's `grad_u`, `k`, and `epsilon` fields:

| Quantity | rms DNS (`b_ref`) | rms Boussinesq |
| :--- | :--- | :--- |
| $b_{xx}$ | 0.420 | 0.000 |
| $b_{yy} - b_{zz}$ | 0.091 | 0.000 |
| $b_{yz}$ | 0.0126 | 0.000 |
| $b_{xy}$ | 0.0705 | 0.0984 |

* The dataset's velocity gradient has $\partial_y V$ and $\partial_z V$ on the order of $10^{-13}$ (rms)—that is, **no secondary flow** in that field. This is consistent with linear RANS, though the file does not document the origin of `grad_u`; I treated it as coming from RANS.
* Boussinesq yields **exact zero** for $b_{xx}$, $b_{yy} - b_{zz}$, and $b_{yz}$, and because the prediction is essentially constant, correlation with DNS on those components is uninformative; for shear components $b_{xy}$ and $b_{xz}$, it reproduces them reasonably well (correlation 0.88; rms amplitude 40% above DNS).
* What the TBNN must learn, therefore, is precisely $b_{xx}$, $b_{yy} - b_{zz}$, and $b_{yz}$—the components where the linear model has no information.

This comparison reveals the **structure** of the failure, not the resulting velocity error: that would require an a posteriori evaluation.

## Simulation levels, finite volumes, and a priori vs. a posteriori evaluation

### 10.1 DNS, LES, and RANS

* **DNS** (*direct numerical simulation*): solves Navier–Stokes with no turbulence model, capturing all scales down to $\eta$. Cost $N \sim Re^{9/4}$ grid points (§4.4), plus time-stepping. It is the project's ground truth.
* **LES** (*large-eddy simulation*): resolves large scales and models small scales separated by a filter. Cheaper than DNS, but still expensive; mean statistics come from time averaging.
* **RANS:** solves only for the mean field and models all turbulence via $\overline{u'_i u'_j}$. Low cost (minutes to hours), but depends on the closure model.

In the TBNN workflow, DNS and LES supply the **label** (true $b_{ij}$) and RANS supplies the **features** ($\bar{S}, \bar{R}, k, \varepsilon$).

### 10.2 Finite volumes and OpenFOAM

OpenFOAM solves the governing equations via the **finite volume method**. Starting from the conservative form of a transport equation for $\phi$, with diffusivity $\Gamma$ and source $s$:

$$\partial_t \phi + \partial_j(U_j \phi - \Gamma \partial_j \phi) = s.$$

Integrating over a cell of volume $V$ and applying the divergence theorem,

$$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \phi\,\mathrm{d}V + \sum_f (U_j \phi - \Gamma \partial_j \phi)_f\, n_j A_f = \int_V s\,\mathrm{d}V.$$

The sum runs over cell faces $f$ (area $A_f$, normal $\mathbf{n}$). Conservation is exact by construction: flux leaving one cell enters its neighbor. The numerical scheme's job is to interpolate values and gradients at faces. Pressure-velocity coupling is handled by algorithms such as **SIMPLE** (predicts velocity with the previous pressure, corrects pressure to enforce $\partial_i U_i = 0$, and iterates with under-relaxation). Within the project ecosystem, the Python OpenFOAM ASCII field bridge and TorchScript/JSON export live in `cfd-torch-labs` (`src/io/openfoam.py`, `scripts/openfoam/predict_openfoam_case.py`, and `scripts/openfoam/export_tbnn_openfoam.py`), while the compiled OpenFOAM C++ solver/plugin lives in the dedicated `cfd-openfoam-tbnn` repository.

### 10.3 A priori and a posteriori evaluation

* **A priori:** compares predicted $b_{ij}$ against DNS on the same input fields (without solving any PDE). Fast and simple, but does not tell whether the model improves velocity predictions.
* **A posteriori:** injects $b_{ij}$ into RANS (the momentum equation includes $-\partial_j[2k(b_{ij} + \frac{1}{3}\delta_{ij})]$), solves again, and compares velocity, wall shear stress, etc. This is the test that matters in engineering, and it is much harder because small errors in $b_{ij}$ can amplify (ill-conditioning) [G]. In `cfd-torch-labs`, 2D cross-sectional *a posteriori* secondary-flow RANS validation is implemented in `src/solvers/duct_secondary_rans.py` (see the *TBNN Evolution* guide), while full 3D coupled OpenFOAM validation is planned in the dedicated `cfd-openfoam-tbnn` repository.

## How each quantity is determined in this project

| Quantity | Definition | How to obtain | Where it lives |
| :--- | :--- | :--- | :--- |
| $\partial_j U_i$ | velocity gradient | `grad_u` $(N, 3, 3)$, convention $\partial_j U_i$; in OpenFOAM, `fvc::grad(U)` transposed | `scripts/data/prepare_mcconkey_duct.py` / `src/io/openfoam.py` |
| $S_{ij}, R_{ij}$ | symmetric and antisymmetric parts | $\frac{1}{2}(G \pm G^T)$, scaled via `ling2016` ($k/\varepsilon$) or `wu2018` | `src/physics/turbulence/kinematics.py` |
| $k$ | $\frac{1}{2}\overline{u'_i u'_i}$ | DNS: $\frac{1}{2}\operatorname{tr}$ of Reynolds stress; RANS: model variable. `k_ref` (DNS) and `k` (RANS) | dataset |
| $\varepsilon$ | dissipation | RANS: `epsilon` field; DNS: from $k$ budget (`REF.csv` has no $\varepsilon$ column) | dataset |
| $\overline{u'_i u'_j}$ | Reynolds stress tensor | DNS/LES: statistic; file `reynolds_stress` | dataset |
| $b_{ij}$ | anisotropy | $\overline{u'_i u'_j}/(2k) - \frac{1}{3}\delta_{ij}$; file `b_ref` | dataset |
| $\nu_t$ | eddy viscosity | $C_\mu k^2/\varepsilon$, or the `nut` field | dataset |
| $\tau_w, u_\tau$ | wall friction | wall gradient of $\bar{U}$, or force balance (§3.3) | **not computed in this project** |
| $y^+$ | wall distance in wall units | $y u_\tau/\nu$; original Kaggle `REF.csv` has `REF_yplus` (not copied to `processed/`) | **not verified** |
| $\lambda_\alpha(b)$ | eigenvalues of $b$ | closed-form analytical $3\times 3$ eigensolver (Smith 1961 / Kopp 2008) with Cayley–Hamilton spectral *backward* (`anisotropy_eigenvalues_analytical`) and Rust core in `cfd-kernels-rs` | `src/physics/turbulence/realizability.py` |
| $C_{1c}, C_{2c}, C_{3c}$ | barycentric coordinates | §8.3 + 2D equilateral triangle projection | `src/physics/turbulence/realizability.py` |

**Numerical check** [M]. For the $Re = 3500$ case, $b$ was computed from `reynolds_stress` and `k_ref` using the §8.1 definition and compared against `b_ref`: the maximum difference was $3.5 \times 10^{-3}$ (median $5 \times 10^{-6}$), at the point of smallest $k$ ($6 \times 10^{-5}$), near the wall where dividing by $k$ amplifies the single-precision storage of the files. The trace of $\overline{u'_i u'_j}$ matches $2k$ within $5 \times 10^{-6}$ relative error. The cause of the maximum discrepancy was **attributed** to numerical precision; it was not investigated further.

## Glossary

| Term | Short definition |
| :--- | :--- |
| Anisotropy | Deviation of the Reynolds stress tensor from the isotropic state; measured by $b_{ij}$ |
| Barycentric map | Triangle representing the anisotropy state of $b$ |
| Boussinesq hypothesis | $\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij} - 2\nu_t \bar{S}_{ij}$ |
| Buffer layer | Region $5 \lesssim y^+ \lesssim 30$, between the viscous sublayer and the log-law region |
| Bulk velocity ($U_b$) | Cross-sectional mean velocity: volumetric flow rate divided by area |
| Cauchy equation | Momentum balance written in terms of the stress tensor $\sigma_{ij}$ |
| Closure | Model expressing $\overline{u'_i u'_j}$ in terms of the mean field |
| Continuity | Mass conservation; in incompressible flow, $\partial_i U_i = 0$ |
| Dissipation ($\varepsilon$) | Rate of conversion of turbulent kinetic energy into heat |
| DNS | Direct numerical simulation, with no turbulence model |
| Energy cascade | Transfer of energy from large to small scales in turbulence |
| Fully developed | Mean statistics independent of the streamwise coordinate |
| Hydraulic diameter ($D_h$) | $4A/P$; characteristic length scale for non-circular cross-sections |
| Kolmogorov scales | $\eta, \tau_\eta, u_\eta$: smallest scales of turbulence |
| LES | Large-eddy simulation, with spatial filtering and a subgrid-scale model |
| Mixing length | Length scale $\ell = \kappa y$ defining an eddy viscosity in Prandtl's model |
| Newtonian fluid | Fluid whose viscous stress is proportional to strain rate: $\tau_{ij} = 2\mu S_{ij}$ |
| Production ($P_k$) | Rate of energy transfer from mean flow to turbulence: $-\overline{u'_i u'_j}\bar{S}_{ij}$ |
| RANS | Reynolds-Averaged Navier–Stokes equations |
| Realizability | Condition that $\overline{u'_i u'_j}$ be positive semidefinite: $-\frac{1}{3} \le \lambda(b) \le \frac{2}{3}$ |
| Reynolds number | $Re = UL/\nu$; ratio of inertial to viscous effects |
| Reynolds stress tensor | $\overline{u'_i u'_j}$; additional stress due to velocity fluctuations |
| Secondary flow | Cross-sectional circulation in a duct; Prandtl's second kind when driven by turbulence |
| Viscous sublayer | Region $y^+ \lesssim 5$ where $U^+ = y^+$ |
| Vorticity | $\boldsymbol{\omega} = \nabla \times \mathbf{U}$; twice the local angular velocity |
| Wall function | Boundary condition imposing the log law when the mesh does not resolve the sublayer |
| $u_\tau$ | Friction velocity, $\sqrt{\tau_w/\rho}$ |
| $y^+$ | Wall distance in viscous units, $y u_\tau / \nu$ |

## What this document does not cover or did not verify

* The derivations and constant values ($\kappa, B, C_\mu, C_{\varepsilon 1,2}, \sigma_{k,\varepsilon}$) are general knowledge **and were not checked against the textbooks**; the derivation of the streamwise vorticity equation was done here and verified algebraically by me, **not** against a reference text.
* The step from Cauchy's equation to the Newtonian stress tensor (§2.3) is presented concisely (the full justification relies on the representation theory of linear isotropic tensor functions).
* The $k$-$\omega$ SST model is cited, not derived.
* The correspondence between the Kaggle $Re$ and that of Ling et al. (2016) remains **unverified**.
* Wall quantities ($\tau_w, u_\tau, y^+$) **were not computed** for the project data.
* The companion guide dedicated to the TBNN itself (Pope basis, Wu 2018 47 invariants, differentiable realizability, Deep Ensemble UQ, and *a posteriori* validation) is available in `02-tbnn-evolucao.html`.
