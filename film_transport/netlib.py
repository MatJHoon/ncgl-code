"""Hopping network of one film cell, read from its VOTCA state database.

Marcus rates between all coupled pairs at 300 K, with lambda = intramolecular
reorganization energy (UnCnNe + UcNcCe) and Delta E from the electron site energies
(eAnion). Box vectors are read from the database itself.

By default ncgl-code/ and ncgl-data/ are assumed to sit side by side and the database is
ncgl-data/7_film_transport/kmc/raw/<label>/state_kmc.sql; set KMC_TREE to point elsewhere.
"""
import os, sqlite3
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ncgl-data")
KMC = os.environ.get("KMC_TREE", os.path.join(DATA, "7_film_transport", "kmc", "raw"))
KT = 8.617333e-5 * 300.0        # eV
HBAR = 6.582119569e-16          # eV s


def load(mol, tree=None):
    d = f"{tree or KMC}/{mol}"
    con = sqlite3.connect(f"file:{d}/state_kmc.sql?mode=ro", uri=True)
    seg = con.execute("SELECT id, posX, posY, posZ, eAnion FROM segments ORDER BY id").fetchall()
    pos = np.array([[s[1], s[2], s[3]] for s in seg]) * 10.0           # nm -> A
    E = np.array([s[4] for s in seg])
    pr = con.execute("SELECT seg1, seg2, Jeff2e FROM pairs").fetchall()
    Uo, Ud = con.execute("SELECT UnCnNe, UcNcCe FROM segments LIMIT 1").fetchone()
    lo = con.execute("SELECT MAX(ABS(lOe)) FROM pairs").fetchone()[0] or 0.0
    lam = Uo + Ud + lo
    b = con.execute("SELECT box11, box22, box33 FROM frames LIMIT 1").fetchone()
    L = np.array(b, dtype=float) * 10.0
    a = np.array([p[0] - 1 for p in pr]); bb = np.array([p[1] - 1 for p in pr])
    j2 = np.array([p[2] for p in pr])
    dv = pos[bb] - pos[a]
    dv = dv - L * np.round(dv / L)
    pre = 2 * np.pi / HBAR / np.sqrt(4 * np.pi * lam * KT)
    kf = pre * j2 * np.exp(-((E[bb] - E[a]) + lam) ** 2 / (4 * lam * KT))
    kr = pre * j2 * np.exp(-((E[a] - E[bb]) + lam) ** 2 / (4 * lam * KT))
    p = np.exp(-(E - E.min()) / KT); p /= p.sum()
    return dict(mol=mol, N=len(E), pos=pos, E=E, L=L, lam=lam, j2=j2,
                a=a, b=bb, dv=dv, kf=kf, kr=kr, p=p, G=kf * p[a])
