# Evolução da TBNN: de Pope (1975) a Wu (2018), UQ e Validação A Posteriori
> Base de integridade, equivariância SO(3), 47 invariantes, realizabilidade diferenciável, quantificação de incerteza e acoplamento RANS

Este guia complementa o documento de Mecânica dos Fluidos e cobre a formulação matemática e computacional implementada no repositório **`cfd-torch-labs`** para modelagem de fechamento de turbulência orientada a dados — da formulação seminal de Ling, Kurzawski e Templeton (2016) às evoluções modernas.

## Teorema de representação de Pope (1975) e equivariância estática O(3)

### 1.1 Por que não prever $b_{ij}$ diretamente?

Uma rede neural convencional que mapeia $\nabla \bar{\mathbf{U}} \mapsto b_{ij}$ componente a componente **viola a equivariância ortogonal estática $O(3)$**: rotacionar ou refletir o domínio por uma matriz ortogonal independente do tempo $Q \in O(3)$ ($Q^T Q = I, \dot{Q} = 0, \det Q = \pm 1$) produz previsões incompatíveis com a física.

Para que a relação constitutiva respeite **invariância de Galileu** ($\mathbf{x}^* = \mathbf{x} + \mathbf{V}_0 t$) e **equivariância ortogonal estática $O(3)$**, exige-se:

$$b\!\left(Q S Q^T,\, Q R Q^T\right) = Q\, b(S, R)\, Q^T \qquad \forall Q \in O(3),\; \dot{Q} = 0.$$

> **Distinção rigorosa — objetividade material ($Q(t)$) vs. equivariância estática $O(3)$:** A TBNN padrão parametrizada por $(S, R)$ **não** garante objetividade material (princípio da indiferença de referencial sob rotações dependentes do tempo $Q = Q(t)$), pois o tensor taxa de rotação $R$ **não é objetivo**: $R^* = Q R Q^T + \dot{Q} Q^T$. A objetividade plena em referenciais em rotação exige acoplar explicitamente a taxa de rotação do referencial na forma $R + \Omega^{\text{frame}}$.

### 1.2 Base de integridade de Pope (1975)

Pelo teorema de Cayley–Hamilton em $\mathbb{R}^{3\times 3}$, toda função tensorial isotrópica, simétrica e de traço nulo de um tensor simétrico de traço nulo $\hat{S}$ e de um tensor antissimétrico $\hat{R}$ escreve-se de forma finita e exata como combinação de **10 tensores base** $T^{(1)}, \dots, T^{(10)}$ ponderados por coeficientes escalares que dependem apenas de **5 invariantes** [G]:

$$b_{ij}(\hat{S}, \hat{R}) = \sum_{n=1}^{10} g^{(n)}(\lambda_1, \dots, \lambda_5)\, T^{(n)}_{ij}(\hat{S}, \hat{R}),$$

com os 5 invariantes independentes:

$$\lambda_1 = \operatorname{tr}(\hat{S}^2) \ge 0, \qquad \lambda_2 = \operatorname{tr}(\hat{R}^2) \le 0, \qquad \lambda_3 = \operatorname{tr}(\hat{S}^3), \qquad \lambda_4 = \operatorname{tr}(\hat{R}^2 \hat{S}), \qquad \lambda_5 = \operatorname{tr}(\hat{R}^2 \hat{S}^2).$$

Como cada $\lambda_k$ é um traço de produto matricial, $\operatorname{tr}(Q A Q^T) = \operatorname{tr}(A)$ garante invariância exata dos inputs; e como cada $T^{(n)}$ é polinômio em $\hat{S}, \hat{R}$, satisfaz $T^{(n)}(Q\hat{S}Q^T, Q\hat{R}Q^T) = Q T^{(n)}(\hat{S}, \hat{R}) Q^T$. A hipótese de Boussinesq recupera-se como o caso particular $g^{(1)} = -C_\mu \approx -0{,}09$ e $g^{(2)} = \dots = g^{(10)} = 0$.

No projeto, os 5 invariantes e os 10 tensores estão implementados em `src/physics/turbulence/pope_basis.py` e verificados em `float64` com erro de equivariância $< 10^{-11}$ (`tests/physics/test_pope_basis.py`).

## A arquitetura clássica de Ling et al. (2016) e suas limitações

### 2.1 Escalonamento e camada tensorial

Ling, Kurzawski e Templeton (2016) adimensionalizam os tensores pela escala de tempo turbulenta $\tau_t = k/\varepsilon$:

$$\hat{S} = \frac{k}{\varepsilon}\bar{S}, \qquad \hat{R} = \frac{k}{\varepsilon}\bar{R}.$$

Uma MLP recebe os invariantes normalizados, produz o vetor $g \in \mathbb{R}^{10}$ e contrai-o com os 10 tensores base na camada de saída (`LingTBNN` em `src/models/turbulence/ling2016.py`).

### 2.2 Patologias numéricas observadas pós-2016

Três limitações práticas motivaram as evoluções seguintes na literatura:

1. **Explosão de magnitude dos tensores de alta ordem ($T^{(7)}\dots T^{(10)}$):** quando $\|\hat{S}\|_F$ cresce perto de paredes ou regiões de baixo $\varepsilon$, produtos de 4ª e 5ª ordem explodem na inicialização aleatória, gerando previsões inicialmente quase 100% não realizáveis.
2. **Falta de informação de não-equilíbrio:** $(\hat{S}, \hat{R})$ sozinhos não capturam gradientes de pressão adversos ($\nabla p$) nem transporte turbulento ($\nabla k$).
3. **Mau condicionamento *a posteriori*:** injetar $\hat{b}$ inteiramente como termo-fonte explícito em um solver RANS amplifica pequenos erros de $b_{ij}$ na velocidade média [L].

## Evolução 1: Wu, Xiao & Paterson (2018) — 47 invariantes e decomposição linear/não linear

### 3.1 Escalonamento limitado em norma

Para evitar explosão numérica perto de paredes, Wu, Xiao e Paterson (2018) substituem $k/\varepsilon$ por fatores de normalização limitados em $[0, 1)$:

$$\hat{S} = \frac{\bar{S}}{\|\bar{S}\|_F + \varepsilon/k}, \qquad \hat{R} = \frac{\bar{R}}{\|\bar{R}\|_F + \varepsilon/k}.$$

Os gradientes de pressão $\nabla p$ e de energia cinética turbulenta $\nabla k$ são igualmente adimensionalizados de forma dimensionalmente consistente:

$$\widehat{\nabla k} = \frac{\nabla k}{\|\nabla k\|_2 + \varepsilon/\sqrt{k}}, \qquad \widehat{\nabla p} = \frac{\nabla p}{\|\nabla p\|_2 + \rho \|(\bar{\mathbf{U}}\cdot\nabla)\bar{\mathbf{U}}\|_2}.$$

### 3.2 Tensores antissimétricos $(A_p, A_k)$ e a base de integridade de 47 invariantes

Para preservar a equivariância sob rotações próprias $SO(3)$, cada vetor polar adimensional $\mathbf{v} \in \{\widehat{\nabla p}, \widehat{\nabla k}\}$ é mapeado em um tensor antissimétrico dual via símbolo de Levi-Civita:

$$(A_v)_{ij} = -\epsilon_{ijk} v_k \implies A_{Qv} = (\det Q)\, Q A_v Q^T \quad \forall Q \in O(3).$$

Como $\epsilon_{ijk}$ é um pseudotensor, $A_p$ e $A_k$ são **pseudotensores** (invertem sinal sob reflexões com $\det Q = -1$), motivo pelo qual a equivariância estrita sob $O(3)$ exige atenção à paridade dos produtos de invariantes contendo número ímpar de fatores $A_p$ ou $A_k$.

Aplicando a teoria de invariantes polinomiais de Spencer (1971) ao conjunto de um tensor simétrico de traço nulo e três antissimétricos $\{\hat{S}, \hat{R}, A_p, A_k\}$, obtém-se uma **base de integridade polinomial de 47 invariantes escalares** (com **posto funcional 11**, compatível com os 14 graus de liberdade independentes de $\{\hat{S}, \hat{R}, \nabla p, \nabla k\}$ menos 3 rotações $SO(3)$, e paridade $O(3)$ de 27 invariantes pares e 20 ímpares sob reflexão):

* **2** invariantes puros de $\hat{S}$: $\operatorname{tr}(S^2), \operatorname{tr}(S^3)$;
* **7** invariantes puros de $\{\hat{R}, A_p, A_k\}$;
* **9** invariantes envolvendo $\hat{S}$ e 1 tensor antissimétrico;
* **24** invariantes envolvendo $\hat{S}$ e pares de tensores antissimétricos;
* **5** invariantes envolvendo $\hat{S}$ e os 3 tensores antissimétricos simultaneamente.

No projeto (`src/physics/turbulence/wu2018_invariants.py`), os 47 traços foram verificados em `float64` quanto ao posto funcional 11, paridade sob reflexão $O(3)$ (27 pares / 20 ímpares), independência linear de amostras e invariância $SO(3)$ $< 10^{-11}$ (`tests/physics/test_wu2018_and_uq.py`, `tests/integration/test_audit_fixes.py`).

### 3.3 Estabilização por decomposição implícito/explícito e âncora de Boussinesq

Separar o termo linear ($T^{(1)} = \hat{S}$) dos termos não lineares permite tratar a parcela difusiva **implicitamente** via viscosidade turbulenta efetiva não negativa ($\nu_t^{\text{eff}} = \max(-g^{(1)}, 0) k^2/\varepsilon$ em `ling2016` ou $\nu_t^{\text{eff}} = \max(-g^{(1)}, 0) k / (\|\bar{S}\|_F + \varepsilon/k)$ em `wu2018`) e deixar o restante $b^{\text{exp}} = \hat{b} - b^{\text{imp}}$ no termo-fonte explícito (preservando conservação exata $b^{\text{imp}} + b^{\text{exp}} = \hat{b}$ mesmo em células antidifusivas com $g^{(1)} > 0$):

$$\hat{b}_{ij} = \underbrace{-\frac{\nu_t^{\text{eff}}}{k}\bar{S}_{ij}}_{b^{\text{imp}} \text{ (implícito, } \nu_t^{\text{eff}} \ge 0\text{)}} + \underbrace{\left(\hat{b}_{ij} - b^{\text{imp}}_{ij}\right)}_{b^{\text{exp}} \text{ (explícito)}}.$$

Na arquitetura `ResidualTBNN` (`src/models/turbulence/wu2018_residual.py`), a cabeça de saída é inicializada em zero e somada à âncora física $g^{\text{Bous}} = (-C_\mu, 0, \dots, 0)$, de modo que o treino inicia exatamente no equilíbrio estável de Boussinesq.

### 3.4 Viscosidade turbulenta ótima $\nu_t^*$ e condicionamento (Wu, Xiao, Sun & Wang 2019)

Wu et al. (2019) demonstraram que injetar diretamente tensões de Reynolds previstas por redes neurais no lado direito das equações RANS pode gerar sistemas mal condicionados em números de Reynolds moderados e altos. A solução consiste em projetar a anisotropia alvo $b_{\text{ref}}$ sobre a taxa de deformação $\bar{S}$ para extrair a **viscosidade turbulenta ótima não negativa** (`compute_optimal_eddy_viscosity` em `src/physics/turbulence/kinematics.py`):

$$\nu_t^* = \max\!\left(-\frac{k\,\langle b_{\text{ref}}, \bar{S}\rangle_F}{\|\bar{S}\|_F^2},\, 0\right), \qquad b^{\text{opt-lin}} = -\frac{\nu_t^*}{k}\bar{S}, \qquad b^{\perp,*} = b_{\text{ref}} - b^{\text{opt-lin}}, \qquad \langle b^{\perp,*}, \bar{S}\rangle_F = 0.$$

A arquitetura `Wu2019OptimalNutTBNN` (`src/models/turbulence/wu2019_optimal_nut.py`) acopla duas cabeças $SO(3)$-equivariantes: uma cabeça estritamente difusiva (`softplus`, $g^{(1)} \le 0$) ancorada em $-C_\mu$ para o termo implícito $b^{\text{opt-lin}}$, e uma cabeça ortogonalizada via Gram–Schmidt para $b^\perp$ ($\langle b^\perp, \bar{S}\rangle_F < 10^{-12}$ em `float64`). Avaliada via `evaluate_wu2019_conditioning` no benchmark **Leave-Geometry-Out em 3 sementes (`42, 123, 7`)** (treino em 4 famílias geométricas de McConkey et al. 2021/2024 e teste em 73.755 células inéditas de `periodic_hills`), `Wu2019OptimalNutTBNN` reduz a variância inter-semente de $b^{\text{opt}}$ em 4,4× frente ao `ResidualTBNN` (`0,0582 ± 0,0015` vs `0,0731 ± 0,0066`), e o `DeepEnsembleTBNN` (com *bootstrap* independente por membro) reduz o RMSE global em **28,1% ± 0,6%** vs Boussinesq (**27,7% ± 0,6%** vs `nut_rans` real do $k$-$\omega$ SST, `0,2756` $\to$ `0,1993 ± 0,0017`) com cobertura UQ 68%/95% de **68,4% / 83,5%** (`ECE = 0,078`) [M].

## Evolução 2: Realizabilidade diferenciável e quantificação de incerteza (UQ)

### 4.1 Penalização diferenciável no triângulo de Lumley

Além da contração isotrópica *post-hoc* ($b \leftarrow \alpha b$), impomos realizabilidade durante o treino via autovalores diferenciáveis (`torch.linalg.eigvalsh`) em `src/physics/turbulence/realizability.py`:

$$\mathcal{L}_{\text{real}}(b) = \frac{1}{N} \sum_{c=1}^{N} \sum_{\alpha=1}^{3} \left[ \operatorname{ReLU}\!\left(-\frac{1}{3} - \lambda_\alpha(b_c)\right)^2 + \operatorname{ReLU}\!\left(\lambda_\alpha(b_c) - \frac{2}{3}\right)^2 \right].$$

### 4.2 Deep Ensembles e variância heteroscedástica equivariante

Para detectar extrapolação fora do regime de treino (ex.: número de Reynolds inédito ou cantos do duto), implementamos `HeteroscedasticTBNN` e `DeepEnsembleTBNN` (`src/models/turbulence/uq_ensemble.py`) inspirados em Lakshminarayanan et al. (2017) e Geneva & Zabaras (2019). Cada membro $m = 1, \dots, M$ prevê a média equivariante $\mu^{(m)}_b$ e um escalar **invariante a rotações** $\log \sigma_m^2(\lambda)$, treinado com a perda **$\beta$-NLL** de Seitzer et al. (2022):

$$\mathcal{L}_{\beta\text{-NLL}} = \frac{1}{2}\, \operatorname{sg}(\sigma^2)^\beta \left( \ln \sigma^2 + \frac{\|b_{\text{ref}} - \mu_b\|_F^2}{9\sigma^2} \right).$$

Pela lei da variância total, a incerteza preditiva decompõe-se em parcelas **epistêmica** (desacordo entre membros) e **aleatória** (ruído dos dados):

$$\bar{b} = \frac{1}{M}\sum_{m=1}^{M} \mu^{(m)}_b, \qquad \sigma_{\text{tot}}^2 = \underbrace{\frac{1}{M-1}\sum_{m=1}^{M} (\mu^{(m)}_b - \bar{b})^2}_{\sigma_{\text{epi}}^2 \text{ (Bessel)}} + \underbrace{\frac{1}{M}\sum_{m=1}^{M} \sigma_m^2}_{\sigma_{\text{alea}}^2}.$$

## Evolução 3: Validação a posteriori em PyTorch e ponte para OpenFOAM

### 5.1 Solver espectral 2D da seção do duto quadrado

Para fechar o ciclo além do erro *a priori* em $b_{ij}$, o módulo `src/solvers/duct_secondary_rans.py` resolve diretamente em PyTorch o sistema acoplado estacionário vorticidade longitudinal–função corrente $(\Omega_x, \Psi)$ na seção $(y, z) \in [-h, h]^2$:

$$\bar{V}\partial_y \Omega_x + \bar{W}\partial_z \Omega_x = \nabla_\perp \cdot (\nu_{\text{eff}} \nabla_\perp \Omega_x) + \partial_y\partial_z\left[2k(b_{22}-b_{33})\right] + (\partial_z^2 - \partial_y^2)(2k b_{23}),$$

$$\nabla_\perp^2 \Psi = -\Omega_x \quad (\Psi|_{\partial\Omega} = 0), \qquad \bar{V} = \partial_z \Psi, \qquad \bar{W} = -\partial_y \Psi.$$

Todo experimento *a posteriori* declara explicitamente um dos três regimes canônicos de acoplamento:

* **`frozen-RANS`:** campo base $(\bar{U}, k, \varepsilon)$ congelado; injeção unidirecional (*one-way*) de $b_{ij}$ fixo para resolver $(\Omega_x, \Psi)$ sem reavaliação iterativa do fechamento (regime do solver em malha esticada $96\times 96$ do DNS de McConkey/Pinelli abaixo e do modo *one-way* em malha uniforme).
* **`semi-coupled`:** atualização bidirecional iterativa do momento transversal $(\bar{V}, \bar{W}, \Omega_x, \Psi)$ com reavaliação da TBNN sobre o gradiente de velocidade atualizado (`closure_fn` no solver uniforme 2D), mantendo o campo axial $\bar{U}(y, z)$ e as escalas turbulentas $(k, \varepsilon)$ congeladas.
* **`full-coupled-RANS`:** sistema RANS 3D completo $(\bar{U}, \bar{V}, \bar{W}, P, k, \varepsilon/\omega)$ resolvido iterativamente com reavaliação de $b_{ij}(\nabla \bar{\mathbf{U}})$ a cada iteração (executado em OpenFOAM-11 no repositório complementar `cfd-openfoam-tbnn`).

A equação de Poisson é diagonalizada exatamente em $O(N^2 \log N)$ via Transformada Seno Discreta 2D (DST-I em malhas uniformes, resíduo $< 10^{-13}$ em `float64`) e via autodecomposição espectral separável em volumes finitos (`solve_poisson_stretched_2d` + termo exato de rotacional para $\nu_{\text{eff}}$ variável verificado a $2{,}22\times 10^{-16}$) em malhas esticadas. Em dados reais de DNS do duto quadrado de McConkey et al. (2021) (regime **`frozen-RANS`**, malha $96\times 96$ esticada 8,15:1, $Re = 2000$ inédito *leave-$Re$-out*), o solver em malha esticada alimentado com $(b_{\text{ref}}, k_{\text{ref}})$ reproduz diretamente o campo real de velocidade secundária DNS `u_ref` com erro relativo $L_2$ de **9,29%** e correlação **$r = 0{,}9986$**, enquanto o `DeepEnsembleTBNN` (Wu-47 + UQ com reamostragem *bootstrap*) reduz o RMSE de Frobenius em **66,7%** frente ao Boussinesq exato (`0,6320` $\to$ `0,2103`), atinge $R^2(b_{22}-b_{33}) = 0{,}6655$, cobertura UQ 68%/95% (5-DoF) de **76,6% / 93,9%** (`ECE = 0,054`) e recupera os 8 vórtices de canto com correlação **$r = 0{,}8456$** (66,92% rel-$L_2$ vs 100% Boussinesq) diretamente frente à velocidade DNS `u_ref` [M]; para validação *a posteriori* 3D em regime **`full-coupled-RANS`**, utiliza-se o repositório complementar `cfd-openfoam-tbnn`.

### 5.2 Exportação para OpenFOAM, C++ e Rust

Os modelos treinados são exportados via `scripts/openfoam/export_tbnn_openfoam.py` em dois contratos sem dependência de Python em tempo de execução:

* **TorchScript (`tbnn_openfoam.pt`):** módulo autossuficiente (com transposição `fvc::grad(U)`, invariantes e projeção de realizabilidade embutidos) para `LibTorch` / `tbnnFoam`;
* **JSON ABI v1.1 (`tbnn_weights.json`):** pesos, estatísticas de normalização, metadados de ensemble/UQ e contrato para motores nativos em **C++17** (`cfd-openfoam-tbnn`) e **Rust** (`cfd-kernels-rs`).

## Referências bibliográficas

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
