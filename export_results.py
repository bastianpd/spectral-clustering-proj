"""Runs all experiments and writes docs/data.json for the interactive page."""
import json, numpy as np
from spectral_core import *
RATIOS = [0.5, 1, 2, 4]
r = lambda a: np.round(np.asarray(a, float), 4).tolist()
def stability(Z, K):   # unlabeled diagnostic: agreement of k-means across disjoint seed sets
    return float(ARI(kmeans(Z, K, range(0, 5)), kmeans(Z, K, range(100, 105))))
def run(name, loader):
    X, y, K = loader(); Xs = standardize(X); s0 = sigma0(Xs)
    out = {"name": name, "K": K, "sigma0": s0, "X": r(Xs), "y": y.tolist(), "sweep": []}
    for nm, lab in [("kmeans", kmeans(Xs, K)), ("gmm", gmm_labels(Xs, K))]:
        out[nm] = {"labels": lab.tolist(), "ari": ARI(y, lab), "ami": AMI(y, lab)}
    for q in RATIOS:
        e = {"ratio": q}
        for kind in ("unnorm", "sym"):
            lab, vals, U = spectral_clustering(Xs, K, q * s0, kind)
            W = affinity(Xs, q * s0); _, _, d, z = laplacians(W)
            cols = [1, 2] if K == 3 else [0, 1]
            e[kind] = {"labels": lab.tolist(), "emb": r(U[:, cols]), "eig": r(vals[:10]),
                       "ari": ARI(y, lab), "ami": AMI(y, lab), "stab": stability(U, K),
                       "gap": float(vals[K] - vals[K - 1]), "dmin": float(d.min()), "dmax": float(d.max()), "zero": z}
        out["sweep"].append(e)
    return out
if __name__ == "__main__":
    D = [run("A · Clusters esféricos", dataset_A), run("B · Luas", dataset_moons), run("B2 · Círculos", dataset_circles)]
    json.dump(D, open("docs/data.json", "w"))
    print(f"{'dataset':26s}{'method':22s}ARI    AMI")
    for d in D:
        print(f"{d['name']:26s}{'K-means raw':22s}{d['kmeans']['ari']:.3f}  {d['kmeans']['ami']:.3f}")
        print(f"{'':26s}{'GMM':22s}{d['gmm']['ari']:.3f}  {d['gmm']['ami']:.3f}")
        for e in d["sweep"]:
            for k in ("unnorm", "sym"):
                print(f"{'':26s}{k+' s/s0='+str(e['ratio']):22s}{e[k]['ari']:.3f}  {e[k]['ami']:.3f}  gap={e[k]['gap']:.4f} stab={e[k]['stab']:.2f}")
