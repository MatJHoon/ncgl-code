#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import optuna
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
        print("[INFO] cuML detected — KMeans and PCA will run on GPU.")
    except Exception:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        print("[INFO] cuML not found — falling back to sklearn (CPU).")
else:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
RDLogger.DisableLog("rdApp.*")

def _worker_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    RDLogger.DisableLog("rdApp.*")

def read_smiles(path: str) -> list[str]:
    smiles_list: list[str] = []
    with open(path, "r") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split()[0]
            mol = Chem.MolFromSmiles(token)
            if mol is None:
                continue
            smiles_list.append(token)
    return smiles_list

def canonicalize(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None

def read_smiles_set(path: str) -> set[str]:
    canon_set: set[str] = set()
    with open(path) as fh:
        for line in fh:
            smi = line.strip().split()[0] if line.strip() else ""
            if not smi or smi.startswith("#"):
                continue
            canon = canonicalize(smi)
            if canon:
                canon_set.add(canon)
    return canon_set

def write_smiles_file(path: str, smiles_set: set[str], header: str = "") -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        if header:
            fh.write(f"# {header}\n")
        for smi in sorted(smiles_set):
            fh.write(smi + "\n")

def append_smiles_file(path: str, smiles_set: set[str], header: str = "") -> None:
    with open(path, "a") as fh:
        if header:
            fh.write(f"# {header}\n")
        for smi in sorted(smiles_set):
            fh.write(smi + "\n")

def _fp_row_for_smi(args: tuple[str, int, int]) -> list[int]:
    smi, radius, n_bits = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [0] * n_bits
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return [int(b) for b in bv]

def _q_for_molecule(args: tuple) -> float:
    xi_str, own_str, other_str_list = args
    xi_fp    = DataStructs.CreateFromBitString(xi_str)
    own_fp   = DataStructs.CreateFromBitString(own_str)
    own_sim  = DataStructs.TanimotoSimilarity(xi_fp, own_fp)
    if not other_str_list:
        return own_sim
    best_other = max(
        DataStructs.TanimotoSimilarity(
            xi_fp, DataStructs.CreateFromBitString(ob))
        for ob in other_str_list
    )
    return own_sim - best_other

def cluster_tanimoto_silhouette(
    bvs: list,
    labels: np.ndarray,
    medoid_indices: list[int],
    n_workers: int = 1,
) -> float:
    n_mols = len(bvs)
    k      = len(medoid_indices)

    fp_strs      = [DataStructs.BitVectToText(bv) for bv in bvs]
    medoid_strs  = [fp_strs[idx] for idx in medoid_indices]

    mol_args = []
    for i in range(n_mols):
        own_cluster     = int(labels[i])
        own_med_str     = medoid_strs[own_cluster]
        other_med_strs  = [medoid_strs[j] for j in range(k) if j != own_cluster]
        mol_args.append((fp_strs[i], own_med_str, other_med_strs))

    if n_workers <= 1:
        q_scores = [_q_for_molecule(a) for a in mol_args]
    else:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 initializer=_worker_init) as pool:
            q_scores = list(pool.map(_q_for_molecule, mol_args))

    return float(np.mean(q_scores))

def smiles_to_fp_matrix(
    smiles_list: list[str],
    radius: int = 2,
    n_bits: int = 2048,
    n_workers: int = 1,
) -> np.ndarray:
    args = [(smi, radius, n_bits) for smi in smiles_list]
    if n_workers <= 1:
        rows = [_fp_row_for_smi(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 initializer=_worker_init) as pool:
            rows = list(pool.map(_fp_row_for_smi, args))
    return np.array(rows, dtype=np.float32)

def smiles_to_bitvects(
    smiles_list: list[str],
    radius: int,
    n_bits: int,
    n_workers: int = 1,
) -> list:
    args = [(smi, radius, n_bits) for smi in smiles_list]
    if n_workers <= 1:
        rows = [_fp_row_for_smi(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 initializer=_worker_init) as pool:
            rows = list(pool.map(_fp_row_for_smi, args))
    bvs = []
    for row in rows:
        bv = DataStructs.ExplicitBitVect(n_bits)
        for i, bit in enumerate(row):
            if bit:
                bv.SetBit(i)
        bvs.append(bv)
    return bvs

def apply_pca(X: np.ndarray, n_components: int) -> tuple[np.ndarray, object]:
    cap = min(X.shape[0], X.shape[1]) - 1
    n_components = max(1, min(n_components, cap))
    pca = PCA(n_components=n_components)
    if CUML_AVAILABLE:
        X_gpu  = cp.asarray(X)
        X_pca  = pca.fit_transform(X_gpu)
        return cp.asnumpy(X_pca), pca
    else:
        return pca.fit_transform(X), pca

def run_kmeans(
    X_pca: np.ndarray,
    k: int,
    seed: int = 0,
    init: str = "k-means++",
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, X_pca.shape[0])
    if CUML_AVAILABLE:
        km = KMeans(n_clusters=k, random_state=seed, max_iter=max_iter)
        X_gpu  = cp.asarray(X_pca)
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
        dists = cdist([center], X_pca[mask], "euclidean")
        closest.append(int(mask[np.argmin(dists)]))
    return closest

def kmeans_clustering_step(
    source_smi: str,
    target_smi: str,
    k: int,
    radius: int,
    n_bits: int,
    pca_dim: int,
    kmeans_seed: int = 0,
    kmeans_init: str = "k-means++",
    kmeans_iter: int = 300,
    n_workers: int = 1,
) -> tuple[list[str], float]:
    smiles_list = read_smiles(source_smi)
    n_mols = len(smiles_list)
    if n_mols == 0:
        raise RuntimeError(f"No valid SMILES in {source_smi}")

    k_eff = min(k, n_mols)
    label = os.path.basename(source_smi)

    t0 = time.perf_counter()
    X   = smiles_to_fp_matrix(smiles_list, radius=radius, n_bits=n_bits,
                               n_workers=n_workers)
    bvs = smiles_to_bitvects(smiles_list,  radius=radius, n_bits=n_bits,
                              n_workers=n_workers)
    t_fp = time.perf_counter() - t0
    print(f"    [time] {label}  fingerprints ({n_mols} mols): {t_fp:.2f}s", flush=True)

    t0 = time.perf_counter()
    if pca_dim == n_bits:
        X_pca = X
        t_pca = time.perf_counter() - t0
        print(f"    [time] {label}  PCA skipped (pca_dim={pca_dim} == fp_bits): {t_pca:.2f}s", flush=True)
    else:
        X_pca, _ = apply_pca(X, n_components=pca_dim)
        t_pca = time.perf_counter() - t0
        print(f"    [time] {label}  PCA ({n_mols}×{n_bits}→{X_pca.shape[1]}d): {t_pca:.2f}s", flush=True)

    t0 = time.perf_counter()
    labels, centers = run_kmeans(
        X_pca, k=k_eff, seed=kmeans_seed, init=kmeans_init, max_iter=kmeans_iter
    )
    t_km = time.perf_counter() - t0
    print(f"    [time] {label}  KMeans (k={k_eff}): {t_km:.2f}s", flush=True)

    center_idx    = find_center_indices(X_pca, labels, centers)
    center_smiles = [smiles_list[i] for i in center_idx]

    t0 = time.perf_counter()
    Q = cluster_tanimoto_silhouette(bvs, labels, center_idx, n_workers=n_workers)
    t_tan = time.perf_counter() - t0
    print(f"    [time] {label}  Tanimoto silhouette: {t_tan:.2f}s  Q={Q:.4f}", flush=True)

    os.makedirs(os.path.dirname(target_smi) or ".", exist_ok=True)
    with open(target_smi, "w") as fh:
        fh.write(f"# K-Means cluster centres  k={k_eff}  radius={radius}  "
                 f"bits={n_bits}  pca_dim={pca_dim}\n")
        for smi in center_smiles:
            fh.write(smi + "\n")

    return center_smiles, Q

_FORWARD_RXN = [
    AllChem.ReactionFromSmarts('[ch&r6,CH&r5:1]>>[#6:1](-[c]1[ch]ccc[ch]1)'),
    AllChem.ReactionFromSmarts('[ch&r6:0]>>[nr6:0]'),
    AllChem.ReactionFromSmarts('[cH&r6:1][cH&r6:2]>>[c:1]2cccc[c:2]2'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[c:7][c:8][c:9]1[c:10][c:11][c:12]'
                               '[ch:13][c:14]12>>c1c[c:2]2[c:3][c:4]'
                               '[c:5][c:6]3[c:7][c:8][c:9]4[c:10][c:11]'
                               '[c:12][c:13]1[c:14]4[c:1]32'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[c&!h:7][ch][c:9]1[c:10][c:11][c:12]'
                               '[ch:13][c:14]12>>[c:4]1[c:3][c:2][c:1]2'
                               '[c:6]([c:5]1)[#7:7][c:9]1[c:10][c:11]'
                               '[c:12][c:13][c:14]12'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[ch:7][ch][c:9]1[c:10][c:11][c:12][ch:13]'
                               '[c:14]12>>[c:4]1[c:3][c:2][c:1]2[c:6]'
                               '([c:5]1)[#8:7][c:9]1[c:10][c:11]'
                               '[c:12][c:13][c:14]12'),
    AllChem.ReactionFromSmarts('[c:4]1[c:3][ch:2][c:1]2[c:6]([c:5]1)'
                               '[ch:7][ch][c:9]1[c:10][c:11][c:12][ch:13]'
                               '[c:14]12>>[c:4]1[c:3][c:2][c:1]2[c:6]'
                               '([c:5]1)[#16:7][c:9]1[c:10][c:11][c:12]'
                               '[c:13][c:14]12'),
]

_PHEN_SMARTS = Chem.MolFromSmarts(
    '[c&R1&r6&H:4]1[c&R1&r6:3][n&R1&r6&!H:2][c&R2&r6:1]2'
    '[c&R2&r6:6]([c&R1&r6:5]1)[c&R1&r6:7][c&R1&r6:8]'
    '[c&R2&r6:9]1[c&R1&r6:10][c&R1&r6&H:11][c&R1&r6:12]'
    '[n&R1&r6&!H:13][c&R2&r6:14]12'
)

def _has_phen(mol) -> bool:
    return mol.HasSubstructMatch(_PHEN_SMARTS)

def _reactions_for_mol(smi: str) -> list[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    products: list[str] = []
    for rxn in _FORWARD_RXN:
        try:
            raw = rxn.RunReactants((mol,))
        except Exception:
            continue
        for prod_tuple in raw:
            for prod_mol in prod_tuple:
                try:
                    smi_out = Chem.MolToSmiles(prod_mol, isomericSmiles=True)
                    canon   = canonicalize(smi_out)
                    if canon:
                        products.append(canon)
                except Exception:
                    pass
    return products

def _run_reactions(smiles_list: list[str], n_workers: int = 1) -> set[str]:
    if n_workers <= 1 or len(smiles_list) <= 1:
        products: set[str] = set()
        for smi in smiles_list:
            products.update(_reactions_for_mol(smi))
        return products

    products: set[str] = set()
    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_worker_init) as pool:
        futures = {pool.submit(_reactions_for_mol, smi): smi
                   for smi in smiles_list}
        for fut in as_completed(futures):
            try:
                products.update(fut.result())
            except Exception:
                pass
    return products

def molecule_expander_step(base_dir: str, n: int, n_workers: int = 1) -> int:
    total_path     = os.path.join(base_dir, "total.smi")
    prev_iter_file = os.path.join(base_dir, str(n - 1), f"iter_{n-1}.smi")
    curr_iter_file = os.path.join(base_dir, str(n),     f"iter_{n}.smi")
    curr_all_file  = os.path.join(base_dir, str(n),     f"iter_{n}_all.smi")

    if not os.path.isfile(prev_iter_file):
        raise FileNotFoundError(
            f"Expander: previous file not found: {prev_iter_file}"
        )

    prev_smiles = list(read_smiles_set(prev_iter_file))
    print(f"    [time] expander iter {n}: {len(prev_smiles)} input molecules", flush=True)

    t0 = time.perf_counter()
    all_products = _run_reactions(prev_smiles, n_workers=n_workers)
    t_rxn = time.perf_counter() - t0
    print(f"    [time] expander iter {n}: reactions → {len(all_products)} products  {t_rxn:.2f}s", flush=True)

    phen_raw: set[str] = set()
    non_phen: set[str] = set()
    for smi in all_products:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and _has_phen(mol):
            phen_raw.add(smi)
        else:
            non_phen.add(smi)

    total_smiles = read_smiles_set(total_path) if os.path.isfile(total_path) else set()
    phen_new     = phen_raw - total_smiles

    write_smiles_file(
        curr_iter_file, phen_new,
        header=f"Iteration {n} — {len(phen_new)} new phen molecules"
    )
    append_smiles_file(
        total_path, phen_new,
        header=f"Iteration {n} — {len(phen_new)} new phen molecules"
    )

    write_smiles_file(
        curr_all_file, phen_new | non_phen,
        header=f"Iteration {n} — all molecules"
    )

    return len(phen_new)

def run_trial_pipeline(
    seed_dir: str,
    seed_total: str,
    work_dir: str,
    k: int,
    radius: int,
    n_bits: int,
    pca_dim: int,
    kmeans_seed: int = 0,
    kmeans_init: str = "k-means++",
    kmeans_iter: int = 300,
    n_workers: int = 1,
    verbose: bool = False,
) -> tuple[float, list[float], int]:
    os.makedirs(work_dir, exist_ok=True)

    dst_5     = os.path.join(work_dir, "5")
    dst_total = os.path.join(work_dir, "total.smi")
    print(f"  [trial] copying seed dir {seed_dir} → {dst_5}", flush=True)
    if os.path.exists(dst_5):
        shutil.rmtree(dst_5)
    shutil.copytree(seed_dir, dst_5)

    print(f"  [trial] copying total.smi {seed_total} → {dst_total}", flush=True)
    shutil.copy2(seed_total, dst_total)

    sum_avg_tan = 0.0
    iter_avg_tans: list[float] = []
    for i in range(6, 11):
        prev = i - 1
        prev_folder   = os.path.join(work_dir, str(prev))
        prev_iter_smi = os.path.join(work_dir, str(prev), f"iter_{prev}.smi")
        unclust_smi   = os.path.join(work_dir, str(prev), f"iter_{prev}_unclustered.smi")

        print(f"  [trial iter {i}] clustering iter_{prev}.smi (k={k}) ...", flush=True)

        if os.path.isfile(prev_iter_smi):
            shutil.move(prev_iter_smi, unclust_smi)
        else:
            raise FileNotFoundError(
                f"Expected {prev_iter_smi} for clustering — not found.\n"
                f"Contents of {prev_folder}:\n"
                + "\n".join(os.listdir(prev_folder)
                             if os.path.isdir(prev_folder) else ["(folder missing)"])
            )

        _, avg_tan = kmeans_clustering_step(
            source_smi  = unclust_smi,
            target_smi  = prev_iter_smi,
            k           = k,
            radius      = radius,
            n_bits      = n_bits,
            pca_dim     = pca_dim,
            kmeans_seed = kmeans_seed,
            kmeans_init = kmeans_init,
            kmeans_iter = kmeans_iter,
            n_workers   = n_workers,
        )
        sum_avg_tan += avg_tan
        iter_avg_tans.append(avg_tan)

        print(f"  [trial iter {i}] Q={avg_tan:.4f}  expanding ...", flush=True)

        n_new = molecule_expander_step(base_dir=work_dir, n=i, n_workers=n_workers)

        print(f"  [trial iter {i}] new phen molecules: {n_new:,}", flush=True)

    total_generated = len(read_smiles(dst_total)) if os.path.isfile(dst_total) else 0
    print(f"  [trial] total generated: {total_generated:,}", flush=True)

    return sum_avg_tan, iter_avg_tans, total_generated

class Objective:

    def __init__(
        self,
        seed_dir: str,
        seed_total: str,
        base_work_dir: str,
        k_min: int,
        k_max: int,
        fp_radius_values: list[int],
        fp_bits_values: list[int],
        min_pca_dim: int,
        kmeans_seed: int,
        kmeans_init: str,
        kmeans_iter: int,
        csv_path: str,
        n_workers: int = 1,
        verbose: bool = False,
    ) -> None:
        self.seed_dir         = seed_dir
        self.seed_total       = seed_total
        self.base_work_dir    = base_work_dir
        self.k_min            = k_min
        self.k_max            = k_max
        self.fp_radius_values = fp_radius_values
        self.fp_bits_values   = fp_bits_values
        self.min_pca_dim      = min_pca_dim
        self.kmeans_seed      = kmeans_seed
        self.kmeans_init      = kmeans_init
        self.kmeans_iter      = kmeans_iter
        self.csv_path         = csv_path
        self.n_workers        = n_workers
        self.verbose          = verbose

        self._lock = threading.Lock()

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "trial", "k", "fp_radius", "fp_bits", "pca_dim",
                "Q_iter5", "Q_iter6", "Q_iter7",
                "Q_iter8", "Q_iter9",
                "sum_Q", "total_generated", "feasible", "score",
            ])

    def __call__(self, trial: optuna.Trial) -> float:
        k       = trial.suggest_int("k",        self.k_min, self.k_max)
        radius  = trial.suggest_categorical("fp_radius", self.fp_radius_values)
        n_bits  = trial.suggest_categorical("fp_bits",   self.fp_bits_values)
        pca_dim = trial.suggest_int(
            "pca_dim", self.min_pca_dim, n_bits, step=100
        )

        work_dir = os.path.join(
            self.base_work_dir, f"trial_{trial.number:04d}"
        )

        try:
            sum_avg_tan, iter_avg_tans, total_gen = run_trial_pipeline(
                seed_dir    = self.seed_dir,
                seed_total  = self.seed_total,
                work_dir    = work_dir,
                k           = k,
                radius      = radius,
                n_bits      = n_bits,
                pca_dim     = pca_dim,
                kmeans_seed = self.kmeans_seed,
                kmeans_init = self.kmeans_init,
                kmeans_iter = self.kmeans_iter,
                n_workers   = self.n_workers,
                verbose     = self.verbose,
            )
        except Exception as exc:
            import traceback
            print(f"\n  [WARN] Trial {trial.number} failed: {exc}", flush=True)
            print(f"  [TRACEBACK]\n{traceback.format_exc()}", flush=True)
            broken_dst = work_dir + "_FAILED"
            if os.path.exists(work_dir):
                shutil.move(work_dir, broken_dst)
            return float("-inf")

        feasible = 1_000_000 <= total_gen <= 1_500_000
        feasibility_flag = 1 if feasible else 0

        score = sum_avg_tan * feasibility_flag

        trial.set_user_attr("sum_Q", sum_avg_tan)
        trial.set_user_attr("total_generated",  total_gen)
        trial.set_user_attr("feasible",         feasible)

        with self._lock:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    trial.number, k, radius, n_bits, pca_dim,
                    *[f"{t:.6f}" for t in iter_avg_tans],
                    f"{sum_avg_tan:.6f}", total_gen, int(feasible), f"{score:.6f}",
                ])

            result_dir_name = f"{k}_{radius}_{n_bits}_{pca_dim}"
            result_dir = os.path.join(self.base_work_dir, result_dir_name)
            if os.path.exists(result_dir):
                result_dir = result_dir + f"_t{trial.number}"
            shutil.move(work_dir, result_dir)

        trial.set_user_attr("result_dir", result_dir)

        return score

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Optuna HPO — full K-Means + molecule-expander pipeline "
            "(phenanthroline n-CGL active-learning, iters 6-10)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    io = parser.add_argument_group("Paths")
    io.add_argument(
        "--seed_dir",
        type=str,
        required=True,
        help=(
            "Path to the iteration-5 seed folder (must contain iter_5.smi). "
            "Example: data/initial_set/5"
        ),
    )
    io.add_argument(
        "--seed_total",
        type=str,
        required=True,
        help=(
            "Explicit path to the seed total.smi to copy into each trial. "
            "Example: data/initial_set/total.smi"
        ),
    )
    io.add_argument(
        "--base_work_dir",
        type=str,
        default="hpo_work",
        help="Root directory for per-trial working folders and result subdirs.",
    )
    io.add_argument(
        "--out_dir",
        type=str,
        default="hpo_output",
        help="Directory for hpo_results.csv and best_params.json.",
    )

    hs = parser.add_argument_group("Hyperparameter search space")
    hs.add_argument(
        "--k_min",
        type=int,
        default=100,
        help="Minimum value for k (number of cluster centres).",
    )
    hs.add_argument(
        "--k_max",
        type=int,
        default=10_000,
        help="Maximum value for k (hard ceiling; constrained to ≤ 10 000).",
    )
    hs.add_argument(
        "--fp_radius_values",
        type=int,
        nargs="+",
        default=[2, 3],
        help="Candidate Morgan fingerprint radii.",
    )
    hs.add_argument(
        "--fp_bits_values",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096],
        help="Candidate Morgan fingerprint bit lengths.",
    )
    hs.add_argument(
        "--min_pca_dim",
        type=int,
        default=20,
        help=(
            "Minimum PCA output dimension to search. Optuna will sample "
            "pca_dim from this value up to fp_bits (the selected fingerprint "
            "bit length) in steps of 100. When pca_dim == fp_bits the PCA "
            "step is skipped entirely (raw fingerprint space used for KMeans)."
        ),
    )

    km = parser.add_argument_group("Fixed KMeans settings")
    km.add_argument("--kmeans_seed", type=int, default=0,
                    help="KMeans random seed (reproducibility).")
    km.add_argument("--kmeans_init", type=str, default="k-means++",
                    choices=["k-means++", "random"],
                    help="KMeans centroid initialisation strategy.")
    km.add_argument("--kmeans_iter", type=int, default=300,
                    help="Maximum KMeans iterations per run.")

    opt = parser.add_argument_group("Optuna settings")
    opt.add_argument("--n_trials",   type=int, default=50,
                     help="Number of Optuna trials.")
    opt.add_argument("--sampler",    type=str, default="tpe",
                     choices=["tpe", "random"],
                     help="Optuna sampler (TPE recommended for mixed int/cat spaces).")
    opt.add_argument("--study_name", type=str, default="ncgl_kmeans_hpo",
                     help="Optuna study name.")
    opt.add_argument("--n_jobs",     type=int, default=1,
                     help="Parallel Optuna workers (1 = sequential).")

    parser.add_argument("--verbose", action="store_true",
                        help="Print per-iteration progress within each trial.")
    parser.add_argument(
        "--n_tasks",
        type=int,
        default=1,
        help=(
            "Number of parallel worker processes for the reaction expansion step. "
            "Set to match SLURM --ntasks-per-node for best throughput. "
            "1 = sequential (default)."
        ),
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if args.k_max > 10_000:
        print(f"[WARN] --k_max={args.k_max} exceeds hard ceiling of 10 000; "
              f"clamping to 10 000.")
        args.k_max = 10_000
    if args.k_min < 1:
        args.k_min = 1
    if args.k_min > args.k_max:
        sys.exit(f"[ERROR] k_min ({args.k_min}) > k_max ({args.k_max}).")

    seed_dir = os.path.abspath(args.seed_dir)
    if not os.path.isdir(seed_dir):
        sys.exit(f"[ERROR] --seed_dir not found: {seed_dir}")
    seed_iter5 = os.path.join(seed_dir, "iter_5.smi")
    if not os.path.isfile(seed_iter5):
        sys.exit(
            f"[ERROR] iter_5.smi not found inside --seed_dir: {seed_iter5}\n"
            "        Make sure seed_dir points to the '5/' subfolder."
        )

    seed_total = os.path.abspath(args.seed_total)
    if not os.path.isfile(seed_total):
        sys.exit(f"[ERROR] --seed_total not found: {seed_total}")

    out_dir      = Path(args.out_dir)
    base_work    = Path(args.base_work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_work.mkdir(parents=True, exist_ok=True)

    csv_path  = str(out_dir / "hpo_results.csv")
    json_path = str(out_dir / "best_params.json")

    print(f"\n{'='*68}")
    print("  Optuna HPO — K-Means + Molecule Expander  (n-CGL pipeline)")
    print(f"{'='*68}")
    print(f"  Seed directory   : {seed_dir}")
    print(f"  Seed total.smi   : {seed_total}")
    print(f"  Working root     : {base_work.resolve()}")
    print(f"  Output directory : {out_dir.resolve()}")
    print(f"\n  Hyperparameter search space:")
    print(f"    k              : int [{args.k_min}, {args.k_max}]  (≤ 10 000)")
    print(f"    fp_radius      : {args.fp_radius_values}")
    print(f"    fp_bits        : {args.fp_bits_values}")
    print(f"    pca_dim        : int [{args.min_pca_dim}, fp_bits]  step=100  (== fp_bits → skip PCA)")
    print(f"\n  Optuna: sampler={args.sampler}  n_trials={args.n_trials}"
          f"  n_jobs={args.n_jobs}")
    print(f"  Reaction workers : {args.n_tasks}  (--n_tasks, maps to ntasks-per-node)")
    print(f"  KMeans / PCA     : {'cuML (GPU)' if CUML_AVAILABLE else 'sklearn (CPU)'}")
    print(f"  Objective: maximize  sum(avg_tanimoto per iter) * feasibility(1M-1.5M mols)")
    print(f"{'='*68}\n")

    if args.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=args.kmeans_seed)
    else:
        sampler = optuna.samplers.RandomSampler(seed=args.kmeans_seed)

    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize",
        sampler=sampler,
    )

    objective = Objective(
        seed_dir         = seed_dir,
        seed_total       = seed_total,
        base_work_dir    = str(base_work),
        k_min            = args.k_min,
        k_max            = args.k_max,
        fp_radius_values = args.fp_radius_values,
        fp_bits_values   = args.fp_bits_values,
        min_pca_dim      = args.min_pca_dim,
        kmeans_seed      = args.kmeans_seed,
        kmeans_init      = args.kmeans_init,
        kmeans_iter      = args.kmeans_iter,
        csv_path         = csv_path,
        n_workers        = args.n_tasks,
        verbose          = args.verbose,
    )

    best_so_far = float("-inf")

    def trial_callback(
        study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        nonlocal best_so_far
        v        = trial.value if trial.value is not None else float("nan")
        feasible = trial.user_attrs.get("feasible", "?")
        tot_gen  = trial.user_attrs.get("total_generated", -1)
        sum_tan  = trial.user_attrs.get("sum_avg_tanimoto", float("nan"))
        is_best  = v > best_so_far and v != float("-inf")
        if is_best:
            best_so_far = v
        marker = " ◄ BEST" if is_best else ""
        p = trial.params
        print(
            f"  [{trial.number:>4}] "
            f"k={p.get('k','?'):>6}  "
            f"r={p.get('fp_radius','?')}  "
            f"bits={p.get('fp_bits','?'):>4}  "
            f"pca={p.get('pca_dim','?'):>3}  "
            f"sum_tan={sum_tan:>7.4f}  "
            f"gen={tot_gen:>9,}  "
            f"feas={str(feasible):>5}  "
            f"score={v:>8.4f}"
            f"{marker}",
            flush=True,
        )

    print(f"  {'Trial':>4}   {'k':>6}  r  bits   pca  "
          f"sum_tan   generated  feas     score")
    print(f"  {'-'*70}")

    study.optimize(
        objective,
        n_trials  = args.n_trials,
        n_jobs    = args.n_jobs,
        callbacks = [trial_callback],
    )

    feasible_trials = [
        t for t in study.trials
        if t.user_attrs.get("feasible", False) and t.value is not None
        and t.value != float("-inf")
    ]

    print(f"\n{'='*68}")
    print("  Optimisation complete.")
    print(f"{'='*68}")
    print(f"  Total trials      : {len(study.trials)}")
    print(f"  Feasible trials   : {len(feasible_trials)}")

    if feasible_trials:
        best = max(feasible_trials, key=lambda t: t.value)
        best_params = {
            "k":                best.params["k"],
            "fp_radius":        best.params["fp_radius"],
            "fp_bits":          best.params["fp_bits"],
            "pca_dim":          best.params["pca_dim"],
            "score":            best.value,
            "sum_avg_tanimoto": best.user_attrs.get("sum_avg_tanimoto"),
            "total_generated":  best.user_attrs.get("total_generated"),
            "feasible":         best.user_attrs.get("feasible"),
            "result_dir":       best.user_attrs.get("result_dir"),
            "kmeans_seed":      args.kmeans_seed,
            "kmeans_init":      args.kmeans_init,
            "kmeans_iter":      args.kmeans_iter,
        }
        with open(json_path, "w") as f:
            json.dump(best_params, f, indent=2)

        print(f"\n  Best feasible trial #{best.number}:")
        for key, val in best_params.items():
            print(f"    {key:<22}: {val}")
    else:
        print("\n  [WARN] No feasible trials found (all violated 1M-1.5M constraint).")
        print("         Check k range, seed_dir molecule count, and reaction coverage.")
        best_params = {"error": "no_feasible_trial"}
        with open(json_path, "w") as f:
            json.dump(best_params, f, indent=2)

    print(f"\n  Full results CSV : {csv_path}")
    print(f"  Best params JSON : {json_path}")
    print(f"{'='*68}\n")

if __name__ == "__main__":
    main()
