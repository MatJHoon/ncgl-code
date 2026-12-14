"""sigma_e and <J^2 r^2> of every candidate film -> film_metrics_calc.csv.

sigma_e   : standard deviation of the electron site energies E(e) - E(n) from the QM/MM jobs
            (ncgl-data/7_film_transport/site_energies/<label>/jobs_shard_*.xml), after removing
            sites with |d - median| > 5 x 1.4826 x MAD; in meV.
<J^2 r^2> : mean over neighbour pairs (closest atom-atom distance <= 3.5 A, J^2 > 0) of the
            electron transfer integral squared times the squared centre-of-mass hop distance,
            from the VOTCA state database (ncgl-data/7_film_transport/kmc/raw/<label>/state_kmc.sql);
            in 1e-3 eV^2 A^2.
"""
import csv, glob, os, re, sqlite3, sys
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ncgl-data", "7_film_transport")
CUT = 3.5
MASS = {"C": 12.011, "H": 1.008, "N": 14.007, "O": 15.999}


def sigma_e(mol):
    rows, tagre = {}, re.compile(rf"{re.escape(mol)}_(\d+):([ne])")
    for fn in sorted(glob.glob(f"{DATA}/site_energies/{mol}/jobs_shard_*.xml")):
        for job in ET.parse(fn).getroot().iter("job"):
            if (job.findtext("status") or "").strip() != "COMPLETE":
                continue
            m = tagre.match(job.findtext("tag") or ""); out = job.find("output")
            if not m or out is None:
                continue
            E = out.findtext("E_tot")
            if E is not None and "nan" not in E.lower():
                rows[(int(m.group(1)), m.group(2))] = float(E)
    ids = sorted({i for i, s in rows if s == "n"} & {i for i, s in rows if s == "e"})
    d = np.array([rows[(i, "e")] - rows[(i, "n")] for i in ids])
    mad = np.median(np.abs(d - np.median(d)))
    k = np.abs(d - np.median(d)) <= 5 * 1.4826 * mad
    return 1000 * d[k].std()


def j2r2(mol):
    con = sqlite3.connect(f"file:{DATA}/kmc/raw/{mol}/state_kmc.sql?mode=ro", uri=True)
    L = np.array(con.execute("SELECT box11, box22, box33 FROM frames LIMIT 1").fetchone(), float) * 10
    at = con.execute("SELECT seg, element, posX, posY, posZ FROM atoms ORDER BY id").fetchall()
    seg = np.array([a[0] for a in at]) - 1
    m = np.array([MASS[a[1]] for a in at])
    xyz = np.array([[a[2], a[3], a[4]] for a in at]) * 10
    nseg = seg.max() + 1
    com = np.zeros((nseg, 3))
    for s in range(nseg):
        idx = seg == s; X = xyz[idx]; d = X - X[0]; d -= L * np.round(d / L)
        com[s] = ((X[0] + d) * m[idx, None]).sum(0) / m[idx].sum()
    tree = cKDTree(xyz % L, boxsize=L)
    cl = seg[tree.query_pairs(CUT, output_type="ndarray")]
    cl = cl[cl[:, 0] != cl[:, 1]]
    close = set(map(tuple, np.unique(np.sort(cl, axis=1), axis=0)))
    pr = con.execute("SELECT seg1, seg2, Jeff2e FROM pairs").fetchall()
    a = np.array([p[0] - 1 for p in pr]); b = np.array([p[1] - 1 for p in pr]); j2 = np.array([p[2] for p in pr])
    s = np.array([(min(x, y), max(x, y)) in close for x, y in zip(a, b)]) & (j2 > 0)
    dc = com[a] - com[b]; dc -= L * np.round(dc / L)
    return 1e3 * (j2[s] * (np.linalg.norm(dc, axis=1)[s]) ** 2).mean()


if __name__ == "__main__":
    labels = [r["ea_label"] for r in csv.DictReader(open(f"{DATA}/tables/molecules_40.csv"))]
    labels = sys.argv[1:] or labels
    with open("film_metrics_calc.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["ea_label", "sigma_e_meV", "J2r2_mean_1e-3eV2A2"])
        for mol in labels:
            w.writerow([mol, f"{sigma_e(mol):.1f}", f"{j2r2(mol):.2f}"]); print(mol, flush=True)
