#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import RDLogger
from scipy.spatial.distance import cdist

import multiprocessing as _mp

def _is_main_process() -> bool:
    return _mp.current_process().name == "MainProcess"

CUML_AVAILABLE = False
if _is_main_process():
    try:
        from cuml.cluster import KMeans
        from cuml.decomposition import PCA
        import cupy as cp
        CUML_AVAILABLE = True
    except Exception:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
else:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning)
RDLogger.DisableLog("rdApp.*")

FP_RADIUS = 2
FP_BITS   = 2048
PCA_DIM   = 1800

def _worker_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    RDLogger.DisableLog("rdApp.*")

def read_smiles(path: str) -> list[str]:
    smiles_list: list[str] = []
    with open(path, "r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split()[0]
            mol = Chem.MolFromSmiles(token)
            if mol is None:
                continue
            smiles_list.append(token)
    return smiles_list

def _fp_row_for_smi(args: tuple[str, int, int]) -> list[int]:
    smi, radius, n_bits = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [0] * n_bits
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return [int(b) for b in bv]

def smiles_to_fp_matrix(
    smiles_list: list[str],
    radius: int = FP_RADIUS,
    n_bits: int = FP_BITS,
    n_workers: int = 1,
) -> np.ndarray:
    args = [(smi, radius, n_bits) for smi in smiles_list]
    if n_workers <= 1:
        rows = [_fp_row_for_smi(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 initializer=_worker_init) as pool:
            rows = list(pool.map(_fp_row_for_smi, args, chunksize=256))
    return np.array(rows, dtype=np.float32)

def apply_pca(X: np.ndarray, n_components: int) -> np.ndarray:
    cap = min(X.shape[0], X.shape[1]) - 1
    n_components = max(1, min(n_components, cap))
    pca = PCA(n_components=n_components)
    if CUML_AVAILABLE:
        import cupy as cp
        X_gpu = cp.asarray(X)
        X_pca = pca.fit_transform(X_gpu)
        return cp.asnumpy(X_pca)
    else:
        return pca.fit_transform(X)

def run_kmeans(
    X_pca: np.ndarray,
    k: int,
    seed: int = 0,
    init: str = "k-means++",
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, X_pca.shape[0])
    if CUML_AVAILABLE:
        import cupy as cp
        km = KMeans(n_clusters=k, random_state=seed, max_iter=max_iter)
        X_gpu   = cp.asarray(X_pca)
        labels  = cp.asnumpy(km.fit_predict(X_gpu))
        centers = cp.asnumpy(km.cluster_centers_)
    else:
        km = KMeans(n_clusters=k, random_state=seed, init=init,
                    max_iter=max_iter, n_init="auto")
        labels  = km.fit_predict(X_pca)
        centers = km.cluster_centers_
    return labels, centers

def find_center_indices(
    X_pca: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
) -> list[int]:
    closest: list[int] = []
    for i, center in enumerate(centers):
        mask = np.where(labels == i)[0]
        if len(mask) == 0:
            continue
        dists = cdist([center], X_pca[mask], "euclidean")
        closest.append(int(mask[np.argmin(dists)]))
    return closest

def sample_molecules(
    input_smi: str,
    output_smi: str,
    k: int,
    n_workers: int = 1,
    kmeans_seed: int = 0,
    verbose: bool = True,
) -> list[str]:
    if verbose:
        print(f"[1/5] Reading SMILES from {input_smi} ...")
    smiles_list = read_smiles(input_smi)
    n_mols = len(smiles_list)
    if n_mols == 0:
        sys.exit(f"[ERROR] No valid SMILES found in {input_smi}")

    k_eff = min(k, n_mols)
    if k_eff < k and verbose:
        print(f"  [WARN] Requested k={k} but only {n_mols} molecules available. "
              f"Using k={k_eff}.")
    if verbose:
        print(f"  Total molecules: {n_mols:,}   Sampling: {k_eff:,}")

    if verbose:
        print(f"[2/5] Computing Morgan fingerprints "
              f"(radius={FP_RADIUS}, bits={FP_BITS}) ...")
    t0 = time.perf_counter()
    X = smiles_to_fp_matrix(smiles_list, radius=FP_RADIUS, n_bits=FP_BITS,
                            n_workers=n_workers)
    if verbose:
        print(f"  Done in {time.perf_counter() - t0:.2f}s  "
              f"matrix shape: {X.shape}")

    if verbose:
        print(f"[3/5] PCA reduction ({FP_BITS} → {PCA_DIM} dims) ...")
    t0 = time.perf_counter()
    X_pca = apply_pca(X, n_components=PCA_DIM)
    if verbose:
        print(f"  Done in {time.perf_counter() - t0:.2f}s  "
              f"reduced shape: {X_pca.shape}")

    if verbose:
        print(f"[4/5] K-Means clustering (k={k_eff}) ...")
    t0 = time.perf_counter()
    labels, centers = run_kmeans(X_pca, k=k_eff, seed=kmeans_seed)
    if verbose:
        print(f"  Done in {time.perf_counter() - t0:.2f}s")

    if verbose:
        print(f"[5/5] Selecting medoid molecules ...")
    center_idx = find_center_indices(X_pca, labels, centers)
    center_smiles = [smiles_list[i] for i in center_idx]

    os.makedirs(os.path.dirname(output_smi) or ".", exist_ok=True)
    with open(output_smi, "w") as fh:
        fh.write(f"# K-Means sampled molecules  k={k_eff}  "
                 f"radius={FP_RADIUS}  bits={FP_BITS}  pca_dim={PCA_DIM}\n")
        for smi in center_smiles:
            fh.write(smi + "\n")

    if verbose:
        print(f"\n  Wrote {len(center_smiles)} sampled molecules → {output_smi}")
        backend = "cuML (GPU)" if CUML_AVAILABLE else "sklearn (CPU)"
        print(f"  Backend: {backend}")

    return center_smiles

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sample N representative molecules from a SMILES library "
                    "using PCA + K-Means clustering.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python kmeans_sampler.py --k 500
  python kmeans_sampler.py --k 1000 --input my_library.smi --output sampled_1000.smi
  python kmeans_sampler.py --k 500 --n_tasks 8     # 8 parallel workers
  python kmeans_sampler.py --k 500 --seed 42       # reproducible clustering
""",
    )
    p.add_argument("--k", type=int, required=True,
                   help="Number of molecules to sample (= number of clusters).")
    p.add_argument("--input", type=str, default="total.smi",
                   help="Input SMILES file (default: total.smi).")
    p.add_argument("--output", type=str, default=None,
                   help="Output SMILES file. Default: sampled_{k}.smi")
    p.add_argument("--seed", type=int, default=0,
                   help="Random seed for K-Means (default: 0).")
    p.add_argument("--n_tasks", type=int, default=1,
                   help="Parallel workers for fingerprint computation (default: 1).")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress messages.")
    return p.parse_args()

def main() -> None:
    args = parse_args()

    if args.k < 1:
        sys.exit("[ERROR] --k must be >= 1.")

    input_smi  = args.input
    output_smi = args.output or f"sampled_{args.k}.smi"

    if not os.path.isfile(input_smi):
        sys.exit(f"[ERROR] Input file not found: {input_smi}")

    print(f"\n{'='*60}")
    print(f"  K-Means Molecule Sampler")
    print(f"{'='*60}")
    print(f"  Input          : {input_smi}")
    print(f"  Output         : {output_smi}")
    print(f"  k (N samples)  : {args.k}")
    print(f"  fp_radius      : {FP_RADIUS}")
    print(f"  fp_bits        : {FP_BITS}")
    print(f"  pca_dim        : {PCA_DIM}")
    print(f"  seed           : {args.seed}")
    print(f"  workers        : {args.n_tasks}")
    backend = "cuML (GPU)" if CUML_AVAILABLE else "sklearn (CPU)"
    print(f"  Backend        : {backend}")
    print(f"{'='*60}\n")

    sample_molecules(
        input_smi   = input_smi,
        output_smi  = output_smi,
        k           = args.k,
        n_workers   = args.n_tasks,
        kmeans_seed = args.seed,
        verbose     = not args.quiet,
    )

    print(f"\n{'='*60}")
    print(f"  Done.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
