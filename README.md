# Spectral Clustering com Laplacianos de Grafos

Projeto: implementação **do zero** (NumPy) de spectral clustering (L e L_sym), notebook com derivação, verificações e experiências, e uma **página interativa** (GitHub Pages) que explica o método.
Referência: U. von Luxburg, *A tutorial on spectral clustering*, 2007 — https://arxiv.org/abs/0711.0189

## Estrutura
| Ficheiro | Conteúdo |
|---|---|
| `spectral_core.py` | Afinidade, Laplacianos, eigh, K-means NumPy, spectral clustering |
| `run_checks.py` | Verificações numéricas no grafo pequeno (erros < 1e-8) |
| `export_results.py` | Corre os datasets A, luas, círculos e gera `docs/data.json` |
| `notebooks/spectral_clustering.ipynb` | Notebook pedido (já executado) |
| `notebooks/build_notebook.py` | Regera o notebook |
| `docs/index.html` (+ `data.js`) | Página interativa com 3 simulações animadas (K-means a falhar; grafo + matrizes W, D, L editáveis; morph para o embedding espectral). Só HTML/JS, sem build |

## Correr localmente
```bash
pip install -r requirements.txt
python run_checks.py
python export_results.py          # atualiza docs/data.json
python - <<'PY'
d=open('docs/data.json').read(); open('docs/data.js','w').write('window.DATA='+d+';')
PY
cd notebooks && jupyter notebook spectral_clustering.ipynb
```
Página: abrir `docs/index.html` no browser.

## Publicar no GitHub
```bash
cd spectral-clustering-project
git init && git add . && git commit -m "Spectral clustering: notebook + página interativa"
git branch -M main
git remote add origin https://github.com/<utilizador>/<repositorio>.git
git push -u origin main
```
Depois: **Settings → Pages → Source: Deploy from a branch → Branch `main`, pasta `/docs` → Save**.
A página fica em `https://<utilizador>.github.io/<repositorio>/`.

## Notas metodológicas
- Transdutivo: etiquetas **só** para ARI/AMI; padronização e σ₀ usam apenas X.
- σ₀ = mediana da distância ao 7.º vizinho (ignorando distâncias nulas). Varredura σ/σ₀ ∈ {0.5, 1, 2, 4}.
- Salvaguardas: graus nulos detetados e reportados, `D^(-1/2)` e normas de linhas com proteção, K-means com 10 sementes fixas iguais para ambos os embeddings.
- scikit-learn: apenas dados, métricas e GMM (baseline).
