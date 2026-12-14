# Conceitos de mecânica dos fluidos para o projeto
> Do escoamento ao tensor de anisotropia: conceitos, termos, fórmulas deduzidas e determinação das grandezas

Este texto reúne, em ordem de dependência, os conceitos, termos e fórmulas de mecânica dos fluidos que o projeto pressupõe. A ideia é que alguém sem base em turbulência consiga ler do começo ao fim e chegar a entender **por que** o TBNN existe e **o que** ele prevê. Cada fórmula importante é deduzida a partir de um princípio mais básico, e cada símbolo é definido onde aparece, com sua dimensão e a maneira de obtê-lo.

Convenções de leitura:

* [G]: conhecimento geral de livros-texto (Pope, *Turbulent Flows*; Kundu e Cohen, *Fluid Mechanics*; Versteeg e Malalasekera, *An Introduction to Computational Fluid Dynamics*). As deduções foram escritas para este texto e **não foram conferidas linha a linha** contra esses livros; o leitor deve tratá-las como ponto de partida.
* [M]: medido nos dados do projeto nesta sessão (arquivos em `02_dados_dns_les/processed/`).
* [L]: lido em fonte consultada (artigo ou página), mas não reproduzido.
* Dimensões são dadas em termos de comprimento $L$, tempo $T$ e massa $M$.
* O texto sobre o TBNN em si (invariantes, base tensorial, treino) virá em um documento separado; aqui chegamos até o tensor de anisotropia, que é o alvo do método.

## O meio contínuo e a cinemática do escoamento

### 1.1 Partícula fluida e campo de velocidade

Um fluido é feito de moléculas, mas as escalas que interessam à engenharia são muito maiores que a distância entre elas. Por isso se adota a **hipótese do contínuo**: imagina-se uma *partícula fluida*, um volume pequeno o bastante para ser tratado como um ponto, e grande o bastante para conter muitas moléculas, de modo que grandezas como velocidade e pressão façam sentido nela. Descrevemos o escoamento por **campos**: funções da posição $\mathbf{x} = (x_1, x_2, x_3)$ e do tempo $t$.

* $\mathbf{U}(\mathbf{x}, t)$ com componentes $U_i$ é a **velocidade**, dimensão $LT^{-1}$.
* $p(\mathbf{x}, t)$ é a **pressão**, dimensão $ML^{-1}T^{-2}$.
* $\rho$ é a **massa específica** (dimensão $ML^{-3}$); para água ou ar a baixa velocidade é constante, e o escoamento é dito **incompressível**.
* $\mu$ é a **viscosidade dinâmica** ($ML^{-1}T^{-1}$) e $\nu = \mu/\rho$ é a **viscosidade cinemática** ($L^2T^{-1}$).

**Notação indicial.** Um índice repetido num termo indica soma sobre $1, 2, 3$ (convenção de Einstein): $A_i B_i = A_1 B_1 + A_2 B_2 + A_3 B_3$. O delta de Kronecker $\delta_{ij}$ vale $1$ se $i = j$ e $0$ caso contrário. Escrevemos $\partial_j$ para $\partial/\partial x_j$. Assim, $\partial_i U_i$ é a divergência da velocidade e $\partial_j \partial_j U_i$ é o laplaciano de $U_i$.

### 1.2 Derivada material

Se a grandeza $\phi(\mathbf{x}, t)$ é medida por um observador que acompanha uma partícula fluida, sua posição varia como $\mathrm{d}\mathbf{x}/\mathrm{d}t = \mathbf{U}$. Pela regra da cadeia,

$$\frac{\mathrm{D}\phi}{\mathrm{D}t} = \frac{\partial \phi}{\partial t} + \frac{\partial \phi}{\partial x_j}\frac{\mathrm{d}x_j}{\mathrm{d}t} = \partial_t \phi + U_j \partial_j \phi.$$

A primeira parcela é a variação local no tempo, e a segunda é a **convecção**: a partícula chega a um lugar onde $\phi$ é diferente. A aceleração de uma partícula é $\mathrm{D}U_i/\mathrm{D}t = \partial_t U_i + U_j \partial_j U_i$. O termo $U_j \partial_j U_i$ **é não linear** (velocidade multiplicando seu próprio gradiente), e essa não linearidade é a origem da turbulência e da dificuldade do problema de fechamento.

### 1.3 Gradiente de velocidade, deformação e rotação

O **gradiente de velocidade** é o tensor de segunda ordem $\partial_j U_i$ (9 componentes). Ele diz como a velocidade muda de um ponto para um ponto vizinho. Toda matriz se escreve de modo único como soma de uma parte simétrica e outra antissimétrica: $A = \frac{1}{2}(A + A^T) + \frac{1}{2}(A - A^T)$. Aplicando a $\partial_j U_i$:

$$\partial_j U_i = S_{ij} + R_{ij}, \qquad S_{ij} = \frac{1}{2}(\partial_j U_i + \partial_i U_j), \qquad R_{ij} = \frac{1}{2}(\partial_j U_i - \partial_i U_j).$$

* $S_{ij}$ é o **tensor taxa de deformação** (simétrico). Mede como um elemento de fluido se estica ou se cisalha, dimensão $T^{-1}$. Seu traço $S_{ii} = \partial_i U_i$ é a taxa de variação de volume; no escoamento incompressível vale zero.
* $R_{ij}$ é o **tensor taxa de rotação** (antissimétrico, dimensão $T^{-1}$). Mede a rotação de corpo rígido do elemento.

**Relação com a vorticidade.** A vorticidade é $\boldsymbol{\omega} = \nabla \times \mathbf{U}$, ou seja $\omega_k = \epsilon_{kij} \partial_i U_j$, onde $\epsilon_{kij}$ é o símbolo de Levi-Civita. Calcule, por exemplo, $R_{12} = \frac{1}{2}(\partial_2 U_1 - \partial_1 U_2) = -\frac{1}{2}\omega_3$. Generalizando,

$$R_{ij} = -\frac{1}{2}\epsilon_{ijk}\omega_k.$$

Dois resultados úteis seguem daqui. Primeiro, $R_{ij} R_{ij} = \frac{1}{2}|\boldsymbol{\omega}|^2$ (pois $\epsilon_{ijk}\epsilon_{ijl} = 2\delta_{kl}$), e como $R$ é antissimétrico, $\operatorname{tr}(R^2) = R_{ij} R_{ji} = -R_{ij} R_{ij} = -\frac{1}{2}|\boldsymbol{\omega}|^2 \le 0$. Segundo, $\operatorname{tr}(S^2) = S_{ij} S_{ij} \ge 0$. Esses dois sinais explicam por que os invariantes do TBNN têm sinal definido.

> **Convenção do projeto.** Em todo o código (`grad_u[..., i, j]`) e nos dados da Kaggle, $\text{gradU}_{ij} = \partial_j U_i$, a convenção de Pope e Ling. O `fvc::grad` do OpenFOAM devolve $\partial_i U_j$ (transposto), por isso `from_openfoam_grad` e `src/io/openfoam.py` realizam a transposição explicitamente.

## Conservação de massa e de quantidade de movimento

### 2.1 Massa: a equação da continuidade

Considere um volume de controle fixo $V$ com superfície $\partial V$ e normal externa $\mathbf{n}$. A massa dentro de $V$ é $\int_V \rho\,\mathrm{d}V$. Ela só muda pelo fluxo através da superfície:

$$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \rho\,\mathrm{d}V = -\oint_{\partial V} \rho U_j n_j\,\mathrm{d}A.$$

O **teorema da divergência** (Gauss) transforma a integral de superfície em integral de volume: $\oint \rho U_j n_j\,\mathrm{d}A = \int_V \partial_j(\rho U_j)\,\mathrm{d}V$. Como $V$ é arbitrário, o integrando se anula:

$$\partial_t \rho + \partial_j(\rho U_j) = 0.$$

Com $\rho$ constante, resta a **condição de incompressibilidade**:

$$\partial_i U_i = 0 \iff \operatorname{tr} S = 0.$$

Fisicamente, o volume de uma partícula fluida não muda. A condição vale instantaneamente e também para o campo médio, o que será usado adiante.

### 2.2 Quantidade de movimento: da lei de Newton às equações de Cauchy

A segunda lei de Newton para uma partícula de massa $\rho\,\mathrm{d}V$ afirma que massa vezes aceleração é igual à soma das forças. Há dois tipos de força:

* **Forças de volume** (por exemplo, gravidade ou o gradiente de pressão imposto que mantém o escoamento num duto periódico): $f_i$ por unidade de massa.
* **Forças de superfície**, exercidas pelo fluido vizinho sobre a fronteira da partícula.

Para descrever as forças de superfície introduz-se o **tensor de tensões** $\sigma_{ij}$, definido assim: a força por unidade de área exercida sobre uma superfície de normal $\mathbf{n}$ tem componente $i$ igual a $\sigma_{ij} n_j$. Dimensão: pressão. (O balanço do momento angular de uma partícula infinitesimal mostra que $\sigma_{ij} = \sigma_{ji}$ [G].)

Aplicando o balanço de quantidade de movimento a uma porção material de fluido e usando o teorema da divergência para trocar integrais de superfície por integrais de volume, obtém-se, por ser válido para qualquer volume,

$$\rho \frac{\mathrm{D}U_i}{\mathrm{D}t} = \partial_j \sigma_{ij} + \rho f_i.$$

Esta é a **equação de Cauchy**. Ela vale para qualquer material; falta dizer quem é $\sigma_{ij}$ para o fluido.

### 2.3 Fluido newtoniano e as equações de Navier–Stokes

Num fluido em repouso, a tensão é isotrópica: $\sigma_{ij} = -p\delta_{ij}$, com $p$ a pressão. Em movimento, aparece uma **tensão viscosa** $\tau_{ij}$ que se opõe à deformação:

$$\sigma_{ij} = -p\delta_{ij} + \tau_{ij}.$$

O **modelo newtoniano** postula que $\tau_{ij}$ depende linearmente e isotropicamente do gradiente de velocidade, e que não há tensão viscosa em rotação de corpo rígido (que não deforma nada). Isso só é compatível com $\tau_{ij}$ proporcional a $S_{ij}$. No caso incompressível, com $S_{kk} = 0$:

$$\tau_{ij} = 2\mu S_{ij}.$$

Substituindo e usando $\partial_j S_{ij} = \frac{1}{2}(\partial_j \partial_j U_i + \partial_i \partial_j U_j) = \frac{1}{2}\partial_j \partial_j U_i$ (o último termo some pela incompressibilidade):

$$\partial_j \sigma_{ij} = -\partial_i p + \mu \partial_j \partial_j U_i.$$

Dividindo a equação de Cauchy por $\rho$, chegamos às **equações de Navier–Stokes incompressíveis**:

$$\partial_i U_i = 0, \qquad \partial_t U_i + U_j \partial_j U_i = -\frac{1}{\rho}\partial_i p + \nu \partial_j \partial_j U_i + f_i.$$

Leitura dos termos: o lado esquerdo é a aceleração (variação local mais convecção); à direita estão o gradiente de pressão, a difusão viscosa de quantidade de movimento e a força de volume. São 4 equações para 4 incógnitas ($U_1, U_2, U_3, p$). A pressão não tem equação própria: ela se ajusta a cada instante para que $\partial_i U_i = 0$ seja satisfeita.

## Adimensionalização, número de Reynolds e escalas do duto

### 3.1 O número de Reynolds como razão entre efeitos

Escolha uma velocidade característica $U_0$ e um comprimento $L_0$ e defina variáveis adimensionais $x_i^* = x_i/L_0$, $U_i^* = U_i/U_0$, $t^* = t U_0/L_0$, $p^* = p/(\rho U_0^2)$. Substituindo em Navier–Stokes (sem força de volume) e dividindo por $U_0^2/L_0$:

$$\partial_{t^*} U_i^* + U_j^* \partial_j^* U_i^* = -\partial_i^* p^* + \frac{1}{Re}\partial_j^* \partial_j^* U_i^*, \qquad Re = \frac{U_0 L_0}{\nu}.$$

O **número de Reynolds** $Re$ é, portanto, a razão entre a escala dos efeitos de inércia ($U_0^2/L_0$) e a dos efeitos viscosos ($\nu U_0/L_0^2$). Baixo $Re$: a viscosidade amortece perturbações e o escoamento é **laminar**. Alto $Re$: a não linearidade domina e o escoamento se torna **turbulento**, com flutuações caóticas em muitas escalas. Para duto, a transição ocorre em torno de $Re_b \sim 2000\text{–}3000$ [G]; o projeto usa casos claramente turbulentos.

### 3.2 Diâmetro hidráulico e velocidade média

Para uma seção qualquer, o **diâmetro hidráulico** é

$$D_h = \frac{4A}{P},$$

com $A$ a área da seção e $P$ o perímetro molhado. A definição foi escolhida para que $D_h = D$ num tubo circular ($4 \cdot \pi D^2/4 / \pi D = D$). Para um duto quadrado de lado $2h$ ($A = 4h^2, P = 8h$): $D_h = 2h$.

A **velocidade média de seção** (*bulk velocity*) é a vazão por unidade de área:

$$U_b = \frac{1}{A}\int_A \bar{U}_x\,\mathrm{d}A.$$

O **número de Reynolds de seção** é $Re_b = U_b D_h / \nu$. Cuidado: a literatura define $Re$ de modos diferentes. Pirozzoli et al. usam $Re_b = 2h U_b / \nu$ [L]; o dataset da Kaggle usa a meia-largura $H$ e $U_b$ [L], ou seja, $Re_{\text{Kaggle}} = H U_b / \nu = Re_b / 2$ nessa convenção. **A correspondência com o $Re_b$ de Ling et al. (2016), de 3500 e 2000, não foi verificada neste projeto**; é preciso conferir a definição em cada fonte antes de comparar números.

### 3.3 Balanço de forças e velocidade de atrito

Num duto longo e periódico, o escoamento é **plenamente desenvolvido**: nenhuma estatística média varia na direção $x$ do escoamento. Integrando a equação de quantidade de movimento média na direção $x$ sobre toda a seção e usando o teorema da divergência, os termos convectivo e turbulento se anulam na parede (velocidade e flutuações nulas), e sobra um balanço entre a força de pressão e o atrito:

$$\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right) A = \bar{\tau}_w P,$$

onde $\bar{\tau}_w$ é a **tensão de cisalhamento média na parede** (força por unidade de área) sobre o perímetro. Definimos a **velocidade de atrito**

$$u_\tau = \sqrt{\frac{\bar{\tau}_w}{\rho}} \implies u_\tau^2 = \frac{1}{\rho}\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right)\frac{A}{P} = \frac{D_h}{4\rho}\left(-\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\right).$$

$u_\tau$ não é uma velocidade real do fluido; é uma escala (dimensão $LT^{-1}$) construída para expressar a tensão de parede como velocidade. Para o duto quadrado, $A/P = h/2$ e $u_\tau^2 = \frac{h}{2\rho}(-\mathrm{d}\bar{p}/\mathrm{d}x)$.

O **número de Reynolds de atrito** é

$$Re_\tau = \frac{u_\tau h}{\nu}.$$

Ele mede a razão entre a metade da largura e a escala viscosa $\delta_\nu = \nu/u_\tau$: um duto com $Re_\tau = 1000$ tem 1000 comprimentos viscosos entre a parede e o centro. É a grandeza natural para comparar escoamentos de parede, porque a estrutura próxima à parede depende de $\delta_\nu$.

## Turbulência e médias estatísticas

### 4.1 O que é turbulência

Escoamentos turbulentos são tridimensionais, instáveis e com vórtices de tamanhos muito diferentes. O campo $U_i(\mathbf{x}, t)$ varia de modo irregular, mas suas **estatísticas** (médias, variâncias) são reprodutíveis. Duas observações práticas: (i) a turbulência mistura muito mais que a difusão molecular, de modo que o atrito na parede e a mistura de calor ou massa crescem muito; (ii) resolver todos os detalhes é caro, e por isso se trabalha com médias.

### 4.2 Decomposição de Reynolds

Escreve-se cada grandeza como média mais flutuação:

$$U_i = \bar{U}_i + u'_i, \qquad p = \bar{p} + p', \qquad \text{com } \overline{u'_i} = 0.$$

A barra pode ser **média de conjunto** (sobre muitas realizações do mesmo experimento) ou **média temporal** (num escoamento estatisticamente estacionário, e sob a hipótese de ergodicidade as duas coincidem [G]). A DNS e a LES do projeto usam médias no tempo e ao longo da direção homogênea do duto. As regras de média usadas adiante são:

$$\bar{\bar{f}} = \bar{f}, \qquad \overline{f'} = 0, \qquad \overline{fg} = \bar{f}\bar{g} + \overline{f'g'}, \qquad \overline{\partial_j f} = \partial_j \bar{f}.$$

A terceira regra é a chave do problema: a média de um produto **não** é o produto das médias; sobra a covariância das flutuações $\overline{f'g'}$.

### 4.3 Energia cinética turbulenta

A **energia cinética turbulenta** por unidade de massa é

$$k = \frac{1}{2}\overline{u'_i u'_i} = \frac{1}{2}\left(\overline{u_1^{\prime 2}} + \overline{u_2^{\prime 2}} + \overline{u_3^{\prime 2}}\right), \qquad [k] = L^2 T^{-2}.$$

É metade da soma das variâncias de velocidade. Ela mede a intensidade das flutuações e é uma das variáveis centrais dos modelos RANS.

### 4.4 Cascata de energia, dissipação e escalas de Kolmogorov

As grandes escalas (tamanho $\ell$ da ordem da geometria) recebem energia do escoamento médio, e essa energia é transferida por interações não lineares para escalas cada vez menores (a **cascata**), até que a viscosidade a converta em calor. A **taxa de dissipação** é

$$\varepsilon = 2\nu \overline{s'_{ij} s'_{ij}}, \qquad s'_{ij} = \frac{1}{2}(\partial_j u'_i + \partial_i u'_j), \qquad [\varepsilon] = L^2 T^{-3}.$$

Em regime estacionário e em escalas intermediárias, $\varepsilon$ é também a taxa em que a cascata transfere energia, e depende só das grandes escalas: $\varepsilon \sim u^3/\ell$.

**Escalas de Kolmogorov.** Na menor escala, a viscosidade e a taxa de dissipação são os únicos parâmetros relevantes. Por análise dimensional, buscamos um comprimento $\eta = \nu^a \varepsilon^b$. Com $[\nu] = L^2 T^{-1}$ e $[\varepsilon] = L^2 T^{-3}$:

$$L:\; 2a + 2b = 1, \qquad T:\; -a - 3b = 0 \implies b = -\frac{1}{4},\; a = \frac{3}{4}.$$

Procedendo de modo análogo para tempo e velocidade:

$$\eta = \left(\frac{\nu^3}{\varepsilon}\right)^{1/4}, \qquad \tau_\eta = \left(\frac{\nu}{\varepsilon}\right)^{1/2}, \qquad u_\eta = (\nu \varepsilon)^{1/4}.$$

Usando $\varepsilon \sim U^3/L$ para a escala grande $L$, a razão entre a maior e a menor escala é $L/\eta \sim Re^{3/4}$. Uma malha tridimensional que resolva $\eta$ precisa de $N \sim (L/\eta)^3 \sim Re^{9/4}$ pontos: é a origem do custo proibitivo da DNS em alto $Re$ (§10).

**Escala de tempo turbulenta.** A razão $\tau_t = k/\varepsilon$ ($[T]$) é o tempo de "reciclagem" da energia turbulenta. O TBNN adimensionaliza $S$ e $R$ por $\tau_t$ (capítulo sobre o método).

**Pseudo-dissipação.** A equação de $k$ (§5.3) envolve $\tilde{\varepsilon} = \nu \overline{\partial_j u'_i \partial_j u'_i}$, que difere de $\varepsilon$ por um termo de divergência e coincide com ele em turbulência homogênea [G]. Os modelos usam um ou outro; para este texto, trate-os como a mesma grandeza.

## As equações médias (RANS) e o problema de fechamento

### 5.1 Dedução das equações de Reynolds

Substitua $U_i = \bar{U}_i + u'_i$ e $p = \bar{p} + p'$ em Navier–Stokes e tome a média. Pela linearidade da média, os termos lineares ficam com a mesma forma e a continuidade vira $\partial_i \bar{U}_i = 0$ (e portanto também $\partial_i u'_i = 0$). O termo convectivo é o único que se transforma, pela regra do produto:

$$\overline{U_j \partial_j U_i} = \bar{U}_j \partial_j \bar{U}_i + \overline{u'_j \partial_j u'_i} = \bar{U}_j \partial_j \bar{U}_i + \partial_j \overline{u'_i u'_j},$$

onde a última passagem usa $\partial_j u'_j = 0$. Em regime estacionário e sem força de volume, as **equações de Reynolds (RANS)** são:

$$\bar{U}_j \partial_j \bar{U}_i = -\frac{1}{\rho}\partial_i \bar{p} + \nu \partial_j \partial_j \bar{U}_i - \partial_j \overline{u'_i u'_j}.$$

Comparando com Navier–Stokes, a única diferença é o termo $-\partial_j \overline{u'_i u'_j}$, que age como uma força adicional sobre o escoamento médio.

### 5.2 O tensor de Reynolds e suas propriedades

Define-se o **tensor de tensões de Reynolds** como o tensor simétrico de segunda ordem

$$\overline{u'_i u'_j}, \qquad \left[\overline{u'_i u'_j}\right] = L^2 T^{-2}.$$

Neste texto ele é sempre escrito por extenso, $\overline{u'_i u'_j}$, para não confundi-lo com o tensor de rotação $R_{ij}$ do §1.3. No código do projeto, a matriz de rotação se chama `R` e o tensor de Reynolds é o arquivo `reynolds_stress`.

Propriedades do tensor de Reynolds:

1. **Simétrico:** $\overline{u'_i u'_j} = \overline{u'_j u'_i}$ (6 componentes independentes).
2. **Traço:** $\overline{u'_i u'_i} = 2k$.
3. **Semidefinido positivo:** para qualquer vetor constante $\mathbf{a}$, $a_i a_j \overline{u'_i u'_j} = \overline{(\mathbf{a}\cdot \mathbf{u}')^2} \ge 0$, pois é a média de um quadrado. Portanto todos os autovalores de $\overline{u'_i u'_j}$ são não negativos. É a **realizabilidade** (§8.2).

O sinal: $-\rho \overline{u'_i u'_j}$ é a tensão adicional que as flutuações exercem sobre o escoamento médio, daí o nome de "tensão". A tensão cisalhante turbulenta típica é $-\rho \overline{u'_1 u'_2}$, que domina o atrito longe da parede.

### 5.3 O problema de fechamento e a equação de $k$

As equações RANS têm 4 equações (continuidade e 3 de quantidade de movimento) para $\bar{U}_i$ e $\bar{p}$ (4 incógnitas) **mais** 6 incógnitas novas, as componentes de $\overline{u'_i u'_j}$. Isso é o **problema de fechamento**: o sistema não é fechado. Pode-se escrever equações de transporte para $\overline{u'_i u'_j}$, mas elas trazem correlações de ordem superior ($\overline{u'u'u'}$ etc.), sem fim. É preciso **modelar** $\overline{u'_i u'_j}$ em função do campo médio.

Uma equação exata que será útil é a de $k$. Subtraia as equações RANS de Navier–Stokes para obter a equação da flutuação:

$$\partial_t u'_i + \bar{U}_j \partial_j u'_i + u'_j \partial_j \bar{U}_i + \partial_j\left(u'_i u'_j - \overline{u'_i u'_j}\right) = -\frac{1}{\rho}\partial_i p' + \nu \partial_j \partial_j u'_i.$$

Multiplique por $u'_i$ e tome a média (escoamento médio estacionário). Os termos viram, em ordem:

$$\bar{U}_j \partial_j k = \underbrace{-\overline{u'_i u'_j}\,\partial_j \bar{U}_i}_{P_k} - \partial_j\underbrace{\left(\frac{1}{2}\overline{u'_i u'_i u'_j} + \frac{1}{\rho}\overline{p' u'_j} - \nu \partial_j k\right)}_{\text{transporte}} - \tilde{\varepsilon}.$$

* $\bar{U}_j \partial_j k$: convecção de $k$ pelo escoamento médio.
* $P_k = -\overline{u'_i u'_j}\,\partial_j \bar{U}_i = -\overline{u'_i u'_j}\,\bar{S}_{ij}$ é a **produção**: taxa em que o escoamento médio transfere energia às flutuações. Usamos que $\overline{u'_i u'_j}$ é simétrico para trocar $\partial_j \bar{U}_i$ por sua parte simétrica $\bar{S}_{ij}$ (o termo de rotação $\bar{R}_{ij}$ não contribui).
* O termo de transporte reúne o transporte turbulento, a difusão por pressão e a difusão viscosa.
* $\tilde{\varepsilon}$ é a dissipação (pseudo-dissipação, §4.4).

A produção $P_k$ é importante para o acoplamento *a posteriori*: quando um fechamento TBNN impõe uma anisotropia $a_{ij} = 2k b_{ij}$, a produção consistente correspondente é $P_k = -a_{ij}\partial_j \bar{U}_i$, que deve ser somada às equações de $k$ e $\varepsilon/\omega$ no acoplamento C++ em `cfd-openfoam-tbnn`.

## A parede: tensão, unidades de parede e lei logarítmica

### 6.1 Balanço de tensões num canal e a tensão total

Antes de ir ao duto, use o canal plano plenamente desenvolvido (largura $2h$, direção $y$ normal às paredes) para entender o papel da parede. A equação RANS na direção $x$ se reduz, com $\bar{U} = \bar{U}(y)$ e $\bar{V} = 0$, a

$$0 = -\frac{1}{\rho}\frac{\mathrm{d}\bar{p}}{\mathrm{d}x} + \frac{\mathrm{d}}{\mathrm{d}y}\left(\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'}\right).$$

Integrando em $y$ a partir da parede ($y = 0$), onde $\overline{u'v'} = 0$ (as flutuações se anulam por não deslizamento) e $\nu\,\mathrm{d}\bar{U}/\mathrm{d}y = \tau_w/\rho = u_\tau^2$:

$$\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'} = u_\tau^2 + \frac{1}{\rho}\frac{\mathrm{d}\bar{p}}{\mathrm{d}x}\,y.$$

No plano de simetria ($y = h$) o lado esquerdo é zero, o que impõe $\mathrm{d}\bar{p}/\mathrm{d}x = -\rho u_\tau^2 / h$. Logo

$$\nu\frac{\mathrm{d}\bar{U}}{\mathrm{d}y} - \overline{u'v'} = u_\tau^2\left(1 - \frac{y}{h}\right).$$

**A tensão total** (viscosa mais turbulenta) decresce linearmente da parede ao centro. Perto da parede ($y \ll h$) ela é praticamente constante e igual a $u_\tau^2$.

### 6.2 Unidades de parede

Adimensionalizam-se velocidade e distância com $u_\tau$ e $\nu$:

$$U^+ = \frac{\bar{U}}{u_\tau}, \qquad y^+ = \frac{y u_\tau}{\nu}.$$

$y^+$ é a distância à parede medida em comprimentos viscosos $\delta_\nu = \nu/u_\tau$. É também um "número de Reynolds local": $y^+ = (y)(u_\tau)/\nu$. Perto da parede, o perfil $U^+(y^+)$ é praticamente o mesmo em todos os escoamentos de parede (**universalidade**), e isso é o que permite as leis da parede.

### 6.3 Subcamada viscosa e região logarítmica

**Subcamada viscosa** ($y^+ \lesssim 5$). Aqui as flutuações são amortecidas e $\overline{u'v'} \approx 0$. A equação da tensão total dá $\nu\,\mathrm{d}\bar{U}/\mathrm{d}y = u_\tau^2$, de onde $\bar{U} = u_\tau^2 y/\nu$ e

$$U^+ = y^+.$$

**Região logarítmica** ($y^+ \gtrsim 30$ e $y \ll h$). Longe o bastante da parede, o termo viscoso é desprezível e $-\overline{u'v'} \approx u_\tau^2$. Introduza o **comprimento de mistura** de Prandtl: por analogia com a teoria cinética, o transporte turbulento age como uma viscosidade $\nu_t = \ell^2 |\mathrm{d}\bar{U}/\mathrm{d}y|$, com $\ell = \kappa y$ (o tamanho dos vórtices energéticos cresce linearmente com a distância à parede) e $\kappa$ a **constante de von Kármán**. Então

$$u_\tau^2 = \nu_t \frac{\mathrm{d}\bar{U}}{\mathrm{d}y} = \kappa^2 y^2 \left(\frac{\mathrm{d}\bar{U}}{\mathrm{d}y}\right)^2 \implies \frac{\mathrm{d}\bar{U}}{\mathrm{d}y} = \frac{u_\tau}{\kappa y}.$$

Integrando, $\bar{U} = \frac{u_\tau}{\kappa}\ln y + \text{const}$, ou, em unidades de parede,

$$U^+ = \frac{1}{\kappa}\ln y^+ + B.$$

Os valores típicos $\kappa \approx 0{,}41$ e $B \approx 5$ (a $5{,}2$) vêm de experimentos e de DNS [G]; **eles não foram verificados com dados deste projeto**. Entre as duas regiões fica a **camada tampão** ($5 \lesssim y^+ \lesssim 30$), onde nenhuma das duas leis vale.

### 6.4 Consequência para a malha

Para que um modelo RANS resolva a subcamada viscosa, o primeiro ponto de malha precisa estar em $y^+ \lesssim 1$. Se isso não for possível, usa-se uma **função de parede**, que impõe a lei logarítmica como condição de contorno. A escolha afeta todas as grandezas próximas à parede, inclusive o que o TBNN recebe como entrada.

## Modelagem linear: Boussinesq e o modelo $k$-$\varepsilon$

### 7.1 A hipótese de Boussinesq

A ideia vem de uma analogia: no escoamento laminar, a tensão viscosa é $\tau_{ij} = 2\mu S_{ij}$. Por que não supor que as tensões turbulentas também sejam proporcionais à deformação média? Impõe-se que a parte **desviatória** de $\overline{u'_i u'_j}$ seja proporcional a $\bar{S}_{ij}$, com uma **viscosidade turbulenta** $\nu_t$:

$$\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij} - 2\nu_t \bar{S}_{ij}.$$

O termo $\frac{2}{3}k\delta_{ij}$ garante o traço correto ($\overline{u'_i u'_i} = 2k$, pois $\bar{S}_{ii} = 0$) e representa a parte isotrópica. Comparando com a tensão viscosa, $\nu_t$ aqui não é propriedade do fluido, e sim **do escoamento**: varia de ponto a ponto.

### 7.2 Dimensão de $\nu_t$ e o modelo $k$-$\varepsilon$

Como $[\nu_t] = L^2 T^{-1}$, e as variáveis do modelo são $k$ ($L^2 T^{-2}$) e $\varepsilon$ ($L^2 T^{-3}$), a única combinação com essa dimensão é

$$\nu_t = C_\mu \frac{k^2}{\varepsilon}, \qquad C_\mu = 0{,}09.$$

(Verificação: $L^4 T^{-4} / L^2 T^{-3} = L^2 T^{-1}$.) O modelo $k$-$\varepsilon$ fecha o problema resolvendo duas equações de transporte, uma para $k$ e outra para $\varepsilon$:

$$\frac{\mathrm{D}k}{\mathrm{D}t} = \partial_j\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right)\partial_j k\right] + P_k - \varepsilon,$$

$$\frac{\mathrm{D}\varepsilon}{\mathrm{D}t} = \partial_j\left[\left(\nu + \frac{\nu_t}{\sigma_\varepsilon}\right)\partial_j \varepsilon\right] + C_{\varepsilon 1}\frac{\varepsilon}{k} P_k - C_{\varepsilon 2}\frac{\varepsilon^2}{k}.$$

A equação de $k$ é a do §5.3 com o transporte modelado como difusão com $\nu_t/\sigma_k$ e a produção calculada com Boussinesq: $P_k = 2\nu_t \bar{S}_{ij} \bar{S}_{ij}$. A de $\varepsilon$ não é deduzida de primeiros princípios: é construída por analogia, com constantes calibradas ($C_{\varepsilon 1} \approx 1{,}44, C_{\varepsilon 2} \approx 1{,}92, \sigma_k = 1, \sigma_\varepsilon \approx 1{,}3$ [G]). O modelo $k$-$\omega$ usa a frequência específica $\omega$ com $\varepsilon = C_\mu k \omega$; o $k$-$\omega$ SST de Menter combina $k$-$\omega$ perto da parede com $k$-$\varepsilon$ longe. O dataset da Kaggle usa $k$-$\omega$ SST para o duto.

### 7.3 O que a hipótese não consegue

Boussinesq tem duas propriedades limitantes. Primeiro, ela **alinha** o tensor de Reynolds com o de deformação: todas as componentes do desvio são combinação de $\bar{S}_{ij}$ (em particular, só aparece cisalhamento onde há $\bar{S}_{ij}$ de cisalhamento). Segundo, ela **não distingue as tensões normais**: as diferenças entre $\overline{u^{\prime 2}}$, $\overline{v^{\prime 2}}$ e $\overline{w^{\prime 2}}$ só existem se $\bar{S}_{11}, \bar{S}_{22}, \bar{S}_{33}$ forem diferentes. Num duto retilíneo desenvolvido, essas componentes são nulas. Esse defeito é o foco do restante do texto.

## Anisotropia, realizabilidade e o mapa baricêntrico

### 8.1 Tensor de anisotropia

Separamos o tensor de Reynolds em sua parte isotrópica e sua parte anisotrópica:

$$a_{ij} = \overline{u'_i u'_j} - \frac{2}{3}k\delta_{ij}, \qquad b_{ij} = \frac{a_{ij}}{2k} = \frac{\overline{u'_i u'_j}}{2k} - \frac{1}{3}\delta_{ij}.$$

$a_{ij}$ tem dimensão $L^2 T^{-2}$; **$b_{ij}$ é adimensional** e é o alvo do TBNN. Como $\overline{u'_i u'_i} = 2k$, tem-se $b_{ii} = 1 - 1 = 0$: $b$ tem **traço nulo e é simétrico**, ou seja, 5 componentes independentes.

**Interpretação.** Se as flutuações forem isotrópicas ($\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij}$), então $b = 0$. Se toda a energia estiver numa só direção (flutuações só em $x$, o estado "uma componente"), $\overline{u'_i u'_j} = \operatorname{diag}(2k, 0, 0)$ e $b = \operatorname{diag}(\frac{2}{3}, -\frac{1}{3}, -\frac{1}{3})$. Se estiver igualmente distribuída em duas direções ("duas componentes"), $\overline{u'_i u'_j} = \operatorname{diag}(k, k, 0)$ e $b = \operatorname{diag}(\frac{1}{6}, \frac{1}{6}, -\frac{1}{3})$.

**Boussinesq em termos de $b$.** Dividindo a hipótese por $2k$ e subtraindo $\frac{1}{3}\delta_{ij}$:

$$b_{ij} = -\frac{\nu_t}{k}\bar{S}_{ij} = -C_\mu \frac{k}{\varepsilon}\bar{S}_{ij}.$$

Em palavras: Boussinesq prevê que $b$ é proporcional a $\bar{S}$, com coeficiente $-C_\mu \approx -0{,}09$ quando $\bar{S}$ é adimensionalizado pela escala de tempo $k/\varepsilon$. É o caso particular em que o TBNN tem só o primeiro termo da base, com coeficiente constante.

### 8.2 Realizabilidade

Como visto em §5.2, $\overline{u'_i u'_j}$ é semidefinido positivo. Os autovalores de $\overline{u'_i u'_j} = 2k\left(b_{ij} + \frac{1}{3}\delta_{ij}\right)$ são $2k(\lambda_\alpha + \frac{1}{3})$, onde $\lambda_\alpha$ são os autovalores de $b$ ($\alpha = 1, 2, 3$). Exigir que sejam não negativos dá

$$\lambda_\alpha \ge -\frac{1}{3}.$$

Como $\lambda_1 + \lambda_2 + \lambda_3 = 0$, o autovalor maior satisfaz $\lambda_{\max} = -\lambda_2 - \lambda_3 \le \frac{2}{3}$. As **condições de realizabilidade** são, então:

$$-\frac{1}{3} \le \lambda_\alpha(b) \le \frac{2}{3}.$$

Um modelo que viole isso prevê uma "variância negativa", o que é fisicamente impossível e costuma desestabilizar o solver. Nos 16 casos de duto da Kaggle, a verdade DNS satisfaz o critério em todos os pontos: **0 de 147 456 pontos não realizáveis (tolerância $10^{-6}$)** [M].

### 8.3 O mapa baricêntrico

Ordene os autovalores como $\lambda_1 \ge \lambda_2 \ge \lambda_3$ (com soma nula). O conjunto realizável é um triângulo, cujos vértices são os três estados limite descritos acima. Para representar o estado de anisotropia por um ponto no triângulo, escrevemos $\boldsymbol{\lambda}$ como combinação convexa dos vértices:

$$\boldsymbol{\lambda} = C_{1c}\boldsymbol{\lambda}^{1c} + C_{2c}\boldsymbol{\lambda}^{2c} + C_{3c}\boldsymbol{\lambda}^{3c}, \qquad \boldsymbol{\lambda}^{1c} = \left(\frac{2}{3}, -\frac{1}{3}, -\frac{1}{3}\right),\; \boldsymbol{\lambda}^{2c} = \left(\frac{1}{6}, \frac{1}{6}, -\frac{1}{3}\right),\; \boldsymbol{\lambda}^{3c} = (0, 0, 0),$$

com $C_{1c} + C_{2c} + C_{3c} = 1$. Resolvendo para as três componentes:

$$\lambda_1 = \frac{2}{3}C_{1c} + \frac{1}{6}C_{2c}, \qquad \lambda_2 = -\frac{1}{3}C_{1c} + \frac{1}{6}C_{2c}, \qquad \lambda_3 = -\frac{1}{3}C_{1c} - \frac{1}{3}C_{2c}.$$

Subtraindo e usando $C_{3c} = 1 - C_{1c} - C_{2c}$, obtém-se

$$C_{1c} = \lambda_1 - \lambda_2, \qquad C_{2c} = 2(\lambda_2 - \lambda_3), \qquad C_{3c} = 3\lambda_3 + 1.$$

Interpretação dos vértices: $(C_{1c}, C_{2c}, C_{3c}) = (1, 0, 0)$ é a turbulência de uma componente, $(0, 1, 0)$ de duas componentes e $(0, 0, 1)$ isotrópica. Esse mapa é usado para visualizar, ponto a ponto, quão anisotrópica é a turbulência e se uma previsão cai fora do triângulo.

## O duto de seção quadrada e o escoamento secundário

### 9.1 O escoamento e a geometria

O caso do projeto é o escoamento turbulento, plenamente desenvolvido, em um duto reto de seção quadrada de lado $2h$. Seja $x$ a direção do escoamento e $(y, z)$ as direções da seção. A velocidade principal $\bar{U} \equiv \bar{U}_x(y, z)$ é muito maior que as componentes transversais $\bar{V}, \bar{W}$. A seção tem simetria em relação a reflexões em $y$, em $z$ e à troca $y \leftrightarrow z$ (ordem 8). No dataset da Kaggle, os 16 casos têm 9216 pontos na seção (malha $96 \times 96$), $Re$ de 1100 a 3500 [M], e os rótulos vêm do DNS de Pinelli et al.

### 9.2 Escoamento secundário de Prandtl de segundo tipo

Em um tubo circular, o escoamento médio tem só a componente axial. Num duto de seção quadrada, medições e DNS mostram uma **circulação na seção**, com oito vórtices, dois em cada canto, que transportam fluido das regiões centrais para os cantos. Sua intensidade é da ordem de **1% a 2% da velocidade média** (Pirozzoli et al. [L]). Prandtl chamou de "segundo tipo" o escoamento secundário gerado pela **própria turbulência**, em contraste com o de primeiro tipo, gerado pela curvatura das linhas de corrente, que não existe num duto reto.

### 9.3 Dedução: de onde vem o escoamento secundário

Num duto desenvolvido, $\partial_x = 0$ para todas as estatísticas médias. Escreva as equações RANS para as componentes transversais $\bar{V}(y, z)$ e $\bar{W}(y, z)$, com $\nabla_\perp^2 = \partial_y^2 + \partial_z^2$:

$$\bar{V}\partial_y \bar{V} + \bar{W}\partial_z \bar{V} = -\frac{1}{\rho}\partial_y \bar{p} + \nu \nabla_\perp^2 \bar{V} - \partial_y \overline{v^{\prime 2}} - \partial_z \overline{v'w'},$$

$$\bar{V}\partial_y \bar{W} + \bar{W}\partial_z \bar{W} = -\frac{1}{\rho}\partial_z \bar{p} + \nu \nabla_\perp^2 \bar{W} - \partial_y \overline{v'w'} - \partial_z \overline{w^{\prime 2}}.$$

Defina a **vorticidade longitudinal** $\Omega = \partial_y \bar{W} - \partial_z \bar{V}$. Para eliminar a pressão, derive a segunda equação em $y$, a primeira em $z$, e subtraia. Do lado esquerdo, usando $\partial_y \bar{V} + \partial_z \bar{W} = 0$ (continuidade), os termos restantes reduzem-se a $\bar{V}\partial_y \Omega + \bar{W}\partial_z \Omega$. Do lado direito, sobram:

$$\bar{V}\partial_y \Omega + \bar{W}\partial_z \Omega = \nu \nabla_\perp^2 \Omega + \underbrace{\partial_y \partial_z\left(\overline{v^{\prime 2}} - \overline{w^{\prime 2}}\right) + \left(\partial_z^2 - \partial_y^2\right)\overline{v'w'}}_{\text{fonte turbulenta}}.$$

Esta é a **equação da vorticidade longitudinal**. Seu lado esquerdo é a convecção de $\Omega$ pelo escoamento secundário, o primeiro termo à direita é a difusão viscosa, e os dois últimos são a **fonte turbulenta**: o que gera vorticidade longitudinal é a diferença entre as tensões normais transversais $\overline{v^{\prime 2}} - \overline{w^{\prime 2}}$ e a tensão cisalhante $\overline{v'w'}$ da seção. Ou seja, a fonte é a **anisotropia** do tensor de Reynolds no plano da seção.

### 9.4 Por que Boussinesq não gera o escoamento secundário

Substitua Boussinesq. Para as componentes transversais, $\overline{v^{\prime 2}} = \frac{2}{3}k - 2\nu_t \partial_y \bar{V}$, $\overline{w^{\prime 2}} = \frac{2}{3}k - 2\nu_t \partial_z \bar{W}$ e $\overline{v'w'} = -\nu_t(\partial_z \bar{V} + \partial_y \bar{W})$. A parcela isotrópica $\frac{2}{3}k$ **cancela** na diferença das normais, e todas as demais são proporcionais às próprias velocidades transversais:

$$\overline{v^{\prime 2}} - \overline{w^{\prime 2}} = -2\nu_t(\partial_y \bar{V} - \partial_z \bar{W}), \qquad \overline{v'w'} = -\nu_t(\partial_z \bar{V} + \partial_y \bar{W}).$$

Logo, com $\bar{V} = \bar{W} = 0$ **todos os termos da fonte se anulam**, e a solução sem circulação satisfaz as equações do modelo. A fonte não é gerada pelo escoamento axial; ela só reage a um escoamento secundário que já exista. É por isso que modelos de viscosidade turbulenta lineares ($k$-$\varepsilon$, $k$-$\omega$ SST) preveem escoamento unidimensional no duto. O artigo do dataset registra isso (tradução livre): o modelo de viscosidade linear não consegue prever com precisão os vórtices secundários (McConkey et al. 2021 [L]).

A anisotropia real, ao contrário, é **gerada pela turbulência próxima às paredes e cantos**: nas proximidades de uma parede, a flutuação normal a ela é suprimida, o que cria diferenças entre $\overline{v^{\prime 2}}$ e $\overline{w^{\prime 2}}$ mesmo sem escoamento secundário. É essa fonte que o TBNN precisa reproduzir.

### 9.5 Evidência nos dados do projeto [M]

No caso de $Re = 3500$ da Kaggle (9216 pontos), compararam-se os rótulos DNS ($b_{ij}$ do arquivo `b_ref`) com o que Boussinesq preveria, $b = -C_\mu \bar{S}\,k/\varepsilon$ com $C_\mu = 0{,}09$ e os campos `grad_u`, `k` e `epsilon` do próprio dataset:

| Grandeza | rms DNS (`b_ref`) | rms Boussinesq |
| :--- | :--- | :--- |
| $b_{xx}$ | 0,420 | 0,000 |
| $b_{yy} - b_{zz}$ | 0,091 | 0,000 |
| $b_{yz}$ | 0,0126 | 0,000 |
| $b_{xy}$ | 0,0705 | 0,0984 |

* O gradiente do dataset tem $\partial_y V$ e $\partial_z V$ da ordem de $10^{-13}$ (rms), isto é, **não há escoamento secundário** nesse campo. É coerente com o RANS linear, mas o arquivo não informa a origem do `grad_u`; tratei-o como proveniente do RANS.
* Boussinesq dá **exatamente zero** para $b_{xx}$, $b_{yy} - b_{zz}$ e $b_{yz}$, e, como a previsão é praticamente constante, a correlação com a DNS nessas componentes nem é informativa; já nas de cisalhamento ele reproduz razoavelmente as componentes de cisalhamento $b_{xy}$ e $b_{xz}$ (correlação 0,88; amplitude rms 40% acima da DNS).
* O que o TBNN precisa aprender, portanto, é justamente $b_{xx}$, $b_{yy} - b_{zz}$ e $b_{yz}$, componentes em que o modelo linear não tem informação.

Essa comparação mostra a **estrutura** da falha, não quantifica o erro de velocidade: isso exigiria uma avaliação a posteriori.

## Níveis de simulação, volumes finitos e avaliação a priori e a posteriori

### 10.1 DNS, LES e RANS

* **DNS** (*direct numerical simulation*): resolve Navier–Stokes sem modelo, capturando todas as escalas, até $\eta$. Custo $N \sim Re^{9/4}$ pontos de malha (§4.4), mais o passo de tempo. É a "verdade" do projeto.
* **LES** (*large-eddy simulation*): resolve as grandes escalas e modela as pequenas, separadas por um filtro. Mais barata que a DNS, mas ainda cara; as estatísticas médias vêm de médias no tempo.
* **RANS:** resolve só o campo médio e modela todo o efeito da turbulência por $\overline{u'_i u'_j}$. Custo baixo (poucas horas ou minutos), mas depende do fechamento.

No TBNN, DNS e LES fornecem o **rótulo** ($b_{ij}$ verdadeiro) e a RANS fornece as **features** ($\bar{S}, \bar{R}, k, \varepsilon$).

### 10.2 Volumes finitos e o OpenFOAM

O OpenFOAM resolve as equações pelo **método dos volumes finitos**. Parte-se da forma conservativa de uma equação de transporte para $\phi$, com difusividade $\Gamma$ e fonte $s$:

$$\partial_t \phi + \partial_j(U_j \phi - \Gamma \partial_j \phi) = s.$$

Integrando numa célula de volume $V$ e usando o teorema da divergência,

$$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \phi\,\mathrm{d}V + \sum_f (U_j \phi - \Gamma \partial_j \phi)_f\, n_j A_f = \int_V s\,\mathrm{d}V.$$

A soma é sobre as faces $f$ da célula (área $A_f$, normal $\mathbf{n}$). A conservação é exata por construção: o fluxo que sai de uma célula entra na vizinha. O trabalho do esquema numérico é interpolar valores e gradientes nas faces. O acoplamento entre pressão e velocidade é feito por algoritmos como o **SIMPLE** (prediz a velocidade com a pressão do passo anterior, corrige a pressão para impor $\partial_i U_i = 0$ e repete com sub-relaxação). No ecossistema do projeto, a ponte Python de leitura/escrita de campos OpenFOAM e exportação TorchScript/JSON fica em `cfd-torch-labs` (`src/io/openfoam.py`, `scripts/openfoam/predict_openfoam_case.py` e `scripts/openfoam/export_tbnn_openfoam.py`), enquanto o solver/plugin C++ em OpenFOAM vive no repositório dedicado `cfd-openfoam-tbnn`.

### 10.3 Avaliação a priori e a posteriori

* **A priori:** compara-se $b_{ij}$ previsto contra o da DNS nos mesmos campos de entrada (sem resolver nenhuma equação). É simples e rápido, mas não diz se o modelo melhora a velocidade.
* **A posteriori:** insere-se $b_{ij}$ na RANS (a equação de quantidade de movimento fica com $-\partial_j[2k(b_{ij} + \frac{1}{3}\delta_{ij})]$), resolve-se de novo e compara-se a velocidade, a tensão na parede etc. É o teste que importa para a engenharia, e é muito mais difícil, porque pequenos erros em $b_{ij}$ podem se amplificar (mau condicionamento) [G]. No `cfd-torch-labs`, a avaliação *a posteriori* da seção transversal 2D do duto quadrado já está implementada em `src/solvers/duct_secondary_rans.py` (ver guia *Evolução da TBNN*), ficando o acoplamento 3D completo em OpenFOAM para o repositório dedicado `cfd-openfoam-tbnn`.

## Como cada grandeza é determinada neste projeto

| Grandeza | Definição | Como obter | Onde está |
| :--- | :--- | :--- | :--- |
| $\partial_j U_i$ | gradiente de velocidade | `grad_u` $(N, 3, 3)$, convenção $\partial_j U_i$; no OpenFOAM, `fvc::grad(U)` transposto | `scripts/data/prepare_mcconkey_duct.py` / `src/io/openfoam.py` |
| $S_{ij}, R_{ij}$ | parte simétrica e antissimétrica | $\frac{1}{2}(G \pm G^T)$, escalados por `ling2016` ($k/\varepsilon$) ou `wu2018` | `src/physics/turbulence/kinematics.py` |
| $k$ | $\frac{1}{2}\overline{u'_i u'_i}$ | DNS: $\frac{1}{2}\operatorname{tr}$ do tensor de Reynolds; RANS: variável do modelo. `k_ref` (DNS) e `k` (RANS) | dataset |
| $\varepsilon$ | dissipação | RANS: campo `epsilon`; DNS: do balanço de $k$ (o `REF.csv` não tem coluna de $\varepsilon$) | dataset |
| $\overline{u'_i u'_j}$ | tensor de Reynolds | DNS/LES: estatística; arquivo `reynolds_stress` | dataset |
| $b_{ij}$ | anisotropia | $\overline{u'_i u'_j}/(2k) - \frac{1}{3}\delta_{ij}$; arquivo `b_ref` | dataset |
| $\nu_t$ | viscosidade turbulenta | $C_\mu k^2/\varepsilon$, ou o campo `nut` | dataset |
| $\tau_w, u_\tau$ | atrito na parede | gradiente de $\bar{U}$ na parede, ou balanço de forças (§3.3) | **não calculado neste projeto** |
| $y^+$ | distância em unidades de parede | $y u_\tau/\nu$; o `REF.csv` original da Kaggle tem a coluna `REF_yplus` (não copiada para `processed/`) | **não verificado** |
| $\lambda_\alpha(b)$ | autovalores de $b$ | eigensolver analítico fechado $3\times 3$ (Smith 1961 / Kopp 2008) com *backward* espectral via Cayley–Hamilton (`anisotropy_eigenvalues_analytical`) e núcleo Rust em `cfd-kernels-rs` | `src/physics/turbulence/realizability.py` |
| $C_{1c}, C_{2c}, C_{3c}$ | coordenadas baricêntricas | §8.3 + projeção 2D no triângulo equilátero | `src/physics/turbulence/realizability.py` |

**Conferência numérica** [M]. No caso $Re = 3500$, calculou-se $b$ a partir de `reynolds_stress` e `k_ref` pela definição do §8.1 e comparou-se com `b_ref`: a diferença máxima foi $3{,}5 \times 10^{-3}$ (mediana $5 \times 10^{-6}$), no ponto de menor $k$ ($6 \times 10^{-5}$), um ponto próximo à parede onde a divisão por $k$ amplifica a precisão simples dos arquivos. O traço de $\overline{u'_i u'_j}$ confere com $2k$ a $5 \times 10^{-6}$ em termos relativos. A causa do desvio máximo foi **atribuída** à precisão numérica; não foi investigada.

## Glossário

| Termo | Definição curta |
| :--- | :--- |
| Anisotropia | Desvio do tensor de Reynolds em relação ao estado isotrópico; medida por $b_{ij}$ |
| Bulk velocity ($U_b$) | Velocidade média de seção: vazão dividida pela área |
| Camada tampão | Região $5 \lesssim y^+ \lesssim 30$, entre a subcamada viscosa e a região logarítmica |
| Cascata de energia | Transferência de energia das grandes para as pequenas escalas da turbulência |
| Comprimento de mistura | Escala $\ell = \kappa y$ que define uma viscosidade turbulenta no modelo de Prandtl |
| Continuidade | Conservação de massa; no caso incompressível, $\partial_i U_i = 0$ |
| DNS | Simulação numérica direta, sem modelo de turbulência |
| Diâmetro hidráulico ($D_h$) | $4A/P$; escala de comprimento de seções não circulares |
| Dissipação ($\varepsilon$) | Taxa de conversão de energia cinética turbulenta em calor |
| Equação de Cauchy | Balanço de quantidade de movimento com tensor de tensões $\sigma_{ij}$ |
| Escoamento secundário | Circulação na seção transversal do duto; de Prandtl de segundo tipo quando causada pela turbulência |
| Fechamento | Modelo que expressa $\overline{u'_i u'_j}$ em função do campo médio |
| Fluido newtoniano | Fluido cuja tensão viscosa é proporcional à deformação: $\tau_{ij} = 2\mu S_{ij}$ |
| Função de parede | Condição de contorno que impõe a lei logarítmica quando a malha não resolve a subcamada |
| Hipótese de Boussinesq | $\overline{u'_i u'_j} = \frac{2}{3}k\delta_{ij} - 2\nu_t \bar{S}_{ij}$ |
| Kolmogorov (escalas) | $\eta, \tau_\eta, u_\eta$: menores escalas da turbulência |
| LES | Simulação de grandes escalas, com filtro e modelo de sub-malha |
| Mapa baricêntrico | Triângulo que representa o estado de anisotropia de $b$ |
| Número de Reynolds | $Re = UL/\nu$; razão entre inércia e viscosidade |
| Plenamente desenvolvido | Estatísticas médias independentes da coordenada ao longo do escoamento |
| Produção ($P_k$) | Taxa de transferência de energia do escoamento médio para a turbulência: $-\overline{u'_i u'_j}\bar{S}_{ij}$ |
| RANS | Equações médias de Reynolds-Navier-Stokes |
| Realizabilidade | Condição de que $\overline{u'_i u'_j}$ seja semidefinido positivo: $-\frac{1}{3} \le \lambda(b) \le \frac{2}{3}$ |
| Subcamada viscosa | Região $y^+ \lesssim 5$ em que $U^+ = y^+$ |
| Tensor de Reynolds | $\overline{u'_i u'_j}$; tensão adicional devida às flutuações |
| Vorticidade | $\boldsymbol{\omega} = \nabla \times \mathbf{U}$; dobro da velocidade angular local |
| $u_\tau$ | Velocidade de atrito, $\sqrt{\tau_w/\rho}$ |
| $y^+$ | Distância à parede em unidades viscosas, $y u_\tau / \nu$ |

## O que este documento não cobre ou não verificou

* As deduções e valores de constantes ($\kappa, B, C_\mu, C_{\varepsilon 1,2}, \sigma_{k,\varepsilon}$) são de conhecimento geral **e não foram conferidos contra os livros**; a dedução da equação da vorticidade longitudinal foi feita aqui e verificada algebricamente por mim, **não** contra um texto.
* A passagem de Cauchy para o tensor de tensões newtoniano (§2.3) é apresentada de forma resumida (a justificativa completa envolve a teoria de funções isotrópicas lineares de tensor).
* O modelo $k$-$\omega$ SST é citado, não deduzido.
* A correspondência entre o $Re$ da Kaggle e o de Ling et al. (2016) segue **não verificada**.
* As grandezas de parede ($\tau_w, u_\tau, y^+$) **não foram calculadas** para os dados do projeto.
* O guia complementar dedicado ao TBNN (base de Pope, 47 invariantes de Wu 2018, realizabilidade diferenciável, Deep Ensembles UQ e validação *a posteriori*) está disponível em `02-tbnn-evolucao.html`.
