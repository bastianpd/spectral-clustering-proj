import nbformat as nbf
M = lambda s: nbf.v4.new_markdown_cell(s.strip()); C = lambda s: nbf.v4.new_code_cell(s.strip())
cells = [
M(r"""
# Spectral Clustering com Laplacianos de Grafos
Projeto de MAD · referência: von Luxburg (2007), *A tutorial on spectral clustering*, arXiv:0711.0189.
Implementação **do zero** (NumPy + Matplotlib). scikit-learn só para dados, métricas e o GMM (baseline já estudado).
Convenção: amostras por linha, `X` tem forma `(N, d)`; `W, D, L` têm forma `(N, N)`; `U` tem forma `(N, K)`.
"""),
C("""
import sys; sys.path.insert(0, '..')
import numpy as np, matplotlib.pyplot as plt, time
from spectral_core import *
from run_checks import verify
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .25})
"""),
M(r"""
## 1. Derivação
Grafo com afinidade gaussiana $W_{ij}=e^{-\|x_i-x_j\|^2/2\sigma^2}$ ($W_{ii}=0$), $D_{ii}=\sum_j W_{ij}$, $L=D-W$.

**1.1 Forma quadrática.**
$u^\top L u=\sum_i d_i u_i^2-\sum_{ij}W_{ij}u_iu_j=\tfrac12\Big(\sum_{ij}W_{ij}u_i^2+\sum_{ij}W_{ij}u_j^2-2\sum_{ij}W_{ij}u_iu_j\Big)=\tfrac12\sum_{ij}W_{ij}(u_i-u_j)^2\ge 0.$
$L$ é simétrica (D diagonal, W simétrica) e semidefinida positiva (a forma é ≥ 0). $L\mathbf 1=D\mathbf 1-W\mathbf 1=d-d=0$, logo $0$ é valor próprio com vetor próprio $\mathbf 1$.
*Interpretação:* $u^\top Lu$ mede a **suavidade** de $u$ no grafo: penaliza diferenças entre nós fortemente ligados.

**1.2 Indicadores normalizados.** $H_{ic}=1/\sqrt{|C_c|}$ se $i\in C_c$. Colunas com suportes disjuntos ⇒ $H_c^\top H_{c'}=0$ ($c\ne c'$) e $H_c^\top H_c=|C_c|/|C_c|=1$, i.e. $H^\top H=I$. Pela 1.1:
$(H^\top LH)_{cc}=\tfrac12\sum_{ij}W_{ij}(H_{ic}-H_{jc})^2=\frac{1}{|C_c|}\sum_{i\in C_c,\,j\notin C_c}W_{ij}=\frac{\mathrm{cut}(C_c,\bar C_c)}{|C_c|}$
⇒ $\mathrm{tr}(H^\top LH)=\sum_c \mathrm{cut}(C_c,\bar C_c)/|C_c|$ (RatioCut). Minimizar sobre $H$ discreto é NP-difícil; **relaxamos** $H\to U\in\mathbb R^{N\times K}$:
$\min_U \mathrm{tr}(U^\top LU)\ \text{s.t.}\ U^\top U=I_K.$

**1.3 Lagrange.** $\mathcal L(U,\Lambda)=\mathrm{tr}(U^\top LU)-\mathrm{tr}\big(\Lambda(U^\top U-I)\big)$, $\Lambda$ simétrica. $\nabla_U\mathcal L=2LU-2U\Lambda=0\Rightarrow LU=U\Lambda$.
Diagonalizando $\Lambda=Q\,\mathrm{diag}(\lambda)Q^\top$ e rodando $U$, as colunas são vetores próprios e $\mathrm{tr}(U^\top LU)=\sum_{k}\lambda_k$. Para **minimizar** a soma de $K$ valores próprios escolhemos os $K$ **menores** (Ky Fan). Os maiores dariam o máximo.

**1.4 Normalização por grau.** Restrição $V^\top DV=I$ (clusters pesados por volume). Com $V=D^{-1/2}U$: $\mathrm{tr}(V^\top LV)=\mathrm{tr}(U^\top D^{-1/2}LD^{-1/2}U)$, $U^\top U=I$, e $D^{-1/2}LD^{-1/2}=I-D^{-1/2}WD^{-1/2}=L_{sym}$. Nós de grau alto deixam de dominar; $K$-means nas linhas (normalizadas, Ng–Jordan–Weiss) discretiza: se o grafo tem $K$ componentes ligados, as linhas de $U$ são constantes por componente (pontos distintos e separáveis); com ligações fracas ficam *perto* disso.
"""),
M("## 2. Verificação numérica (grafo pequeno, N = 8)"),
C("""
for k, v in verify().items(): print(f'{k:45s} {v: .3e}   {"OK" if abs(v) < 1e-8 else "FAIL"}')
"""),
M("""
Todos os erros ≲ 1e-15 (tolerância 1e-8). Não comparamos sinais dos vetores próprios (são definidos a menos de sinal).
"""),
M("## 3. Dados, padronização e σ₀"),
C("""
sets = {'A: esféricos': dataset_A(), 'B: luas': dataset_moons(), 'B2: círculos': dataset_circles()}
data = {}
for n, (X, y, K) in sets.items():
    Xs = standardize(X); data[n] = (Xs, y, K, sigma0(Xs))   # nunca usa y para ajustar
    print(f'{n:14s} X{Xs.shape}  K={K}  sigma0={data[n][3]:.4f}')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (n, (Xs, y, K, s0)) in zip(ax, data.items()):
    a.scatter(*Xs.T, c=y, cmap='viridis', s=14); a.set_title(n + ' (cores = referência)')
plt.tight_layout()
"""),
M("""
## 4. Comparação principal em σ = σ₀ (mesmo K-means, 10 sementes fixas, para ambos os embeddings)
"""),
C("""
import pandas as pd
rows, labs = [], {}
for n, (Xs, y, K, s0) in data.items():
    L = {'K-means (raw)': kmeans(Xs, K), 'GMM': gmm_labels(Xs, K)}
    for kind, nm in [('unnorm', 'Espectral L'), ('sym', 'Espectral Lsym')]:
        L[nm] = spectral_clustering(Xs, K, s0, kind)[0]
    labs[n] = L
    for m, l in L.items(): rows.append((n, m, ARI(y, l), AMI(y, l)))
res = pd.DataFrame(rows, columns=['dataset', 'método', 'ARI', 'AMI']); res.pivot(index='método', columns='dataset', values='ARI').round(3)
"""),
C("""
fig, ax = plt.subplots(3, 4, figsize=(15, 10))
for i, (n, (Xs, y, K, s0)) in enumerate(data.items()):
    for j, (m, l) in enumerate(labs[n].items()):
        ax[i, j].scatter(*Xs.T, c=l, cmap='viridis', s=12); ax[i, j].set_title(f'{n} | {m}\\nARI={ARI(y, l):.2f}', fontsize=9)
plt.tight_layout()
"""),
M("ARI/AMI são **apenas avaliação externa**; as etiquetas nunca entram no ajuste."),
M("## 5. Embeddings espectrais e eigengap (primeiros 10 valores próprios de L e Lsym)"),
C("""
fig, ax = plt.subplots(3, 4, figsize=(15, 10))
for i, (n, (Xs, y, K, s0)) in enumerate(data.items()):
    for j, kind in enumerate(['unnorm', 'sym']):
        vals, U = spectral_embedding(Xs, s0, K, kind); c = [1, 2] if K == 3 else [0, 1]
        ax[i, 2*j].scatter(U[:, c[0]], U[:, c[1]], c=y, cmap='viridis', s=12); ax[i, 2*j].set_title(f'{n} | embedding {kind}', fontsize=9)
        ax[i, 2*j+1].plot(range(1, 11), vals[:10], 'o-'); ax[i, 2*j+1].axvline(K + .5, ls='--', c='r')
        ax[i, 2*j+1].set_title(f'autovalores {kind}; gap(K={K}) = {vals[K]-vals[K-1]:.4f}', fontsize=9)
plt.tight_layout()
"""),
M("""
O maior salto entre $\\lambda_K$ e $\\lambda_{K+1}$ (linha vermelha) sugere $K$ — discussão à parte; nas comparações o $K$ é fixo.
"""),
M("## 6. Sensibilidade à largura de banda σ/σ₀ ∈ {0.5, 1, 2, 4} e diagnósticos sem etiquetas"),
C("""
rows = []
for n, (Xs, y, K, s0) in data.items():
    for q in [0.5, 1, 2, 4]:
        for kind in ['unnorm', 'sym']:
            lab, vals, U = spectral_clustering(Xs, K, q * s0, kind)
            _, _, d, z = laplacians(affinity(Xs, q * s0))
            stab = ARI(kmeans(U, K, range(5)), kmeans(U, K, range(100, 105)))
            rows.append((n, q, kind, ARI(y, lab), AMI(y, lab), vals[K]-vals[K-1], d.min(), d.max(), z, stab))
sens = pd.DataFrame(rows, columns=['dataset','σ/σ0','L','ARI','AMI','eigengap','grau_min','grau_max','graus_zero','estab.']); sens.round(4)
"""),
M("""
**Leitura.** σ pequeno ⇒ grafo quase desligado (graus mínimos ~0, nós isolados; o `L` não normalizado sofre — em A com σ=0.5 isola-se um outlier). σ grande ⇒ grafo quase completo, o conjunto de luas/círculos deixa de ser separável e o embedding aproxima-se do K-means em espaço bruto. O eigengap bruto **cresce com σ** (os valores próprios escalam com o grau) por isso não serve sozinho para escolher σ; compara-se o gap *relativo* e a estrutura do grafo. Não usamos ARI para escolher σ.
"""),
M("## 7. Custos: matriz densa N×N"),
C("""
for N in [300, 1000, 2000]:
    X = np.random.default_rng(0).normal(size=(N, 2)); t = time.time()
    L = laplacians(affinity(X, 1.0))[0]; t1 = time.time() - t; t = time.time(); np.linalg.eigh(L); t2 = time.time() - t
    print(f'N={N:5d}  W: {N*N*8/1e6:6.1f} MB (float64)  construir {t1:.3f}s  eigh {t2:.2f}s  (O(N^2) memória, O(N^3) tempo)')
"""),
M("""
## 8. Perguntas para a defesa oral
- Trocar a afinidade por kNN simétrica ou ε-vizinhança: alterar apenas `affinity()`.
- Trocar $L_{sym}$ por $L_{rw}=I-D^{-1}W$: vetores próprios $v=D^{-1/2}u$ (sem normalizar linhas).
- Porque os *menores* valores próprios? Ver 1.3. Porque a normalização de linhas? Ver 1.4.
"""),
]
nb = nbf.v4.new_notebook(); nb.cells = cells
nbf.write(nb, 'spectral_clustering.ipynb')
