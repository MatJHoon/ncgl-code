"""Critical conductance G_c for percolation along a periodic axis.

Pairs are added in order of decreasing G_ij = k_ij p_i. G_c is the G_ij of the pair
that first closes a cycle winding the cell along the chosen axis (union-find with
unwrapped offsets to the cluster root).
"""
import numpy as np


def percolation(c, axis=2):
    N, L = c["N"], c["L"]
    order = np.argsort(-c["G"])
    order = order[c["G"][order] > 0]
    par = np.arange(N)
    off = np.zeros((N, 3))
    rank = np.zeros(N, int)

    def find(x):
        root, acc = x, np.zeros(3)
        while par[root] != root:
            acc += off[root]; root = par[root]
        while par[x] != root:
            nxt, o = par[x], off[x].copy()
            par[x], off[x] = root, acc.copy()
            acc -= o; x = nxt
        return root, (off[x] if x != root else np.zeros(3))

    for k, e in enumerate(order):
        a, b, d, g = c["a"][e], c["b"][e], c["dv"][e], c["G"][e]
        ra, oa = find(a)
        rb, ob = find(b)
        if ra == rb:
            w = oa - d - ob
            if abs(w[axis]) > L[axis] / 2:
                return dict(gc=float(g), n_pairs=k + 1)
        else:
            if rank[ra] < rank[rb]:
                ra, rb, oa, ob, d = rb, ra, ob, oa, -d
            par[rb] = ra
            off[rb] = oa - d - ob
            if rank[ra] == rank[rb]:
                rank[ra] += 1
    return dict(gc=None, n_pairs=len(order))
