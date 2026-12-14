import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mstyle import *
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fig_data import load

ap = argparse.ArgumentParser()
ap.add_argument('--labels', action='store_true')
ap.add_argument('--out', default=HERE)
a = ap.parse_args()

GREEN = '#3DAA4D'
PT = 72/25.4
DIA = 10**0.5

def beeswarm(y, x0, half_w, y_span, box_pt, dia_pt):
    bw_pt, bh_pt = box_pt
    y_pt = np.asarray(y)/y_span*bh_pt
    step = dia_pt/bw_pt*(2*half_w)
    order = np.argsort(y)
    out = np.full(len(y), np.nan)
    for i in order:
        k = 0
        while True:
            for cand in ((x0,) if k == 0 else
                         (x0 + k*step/2, x0 - k*step/2)):
                if abs(cand - x0) > half_w:
                    continue
                ok = True
                for j in range(len(y)):
                    if np.isnan(out[j]):
                        continue
                    dx = (cand - out[j])/(2*half_w)*bw_pt
                    if np.hypot(dx, y_pt[i] - y_pt[j]) < dia_pt:
                        ok = False
                        break
                if ok:
                    out[i] = cand
                    break
            if not np.isnan(out[i]) or k > 40:
                break
            k += 1
        if np.isnan(out[i]):
            out[i] = x0
    return out

d, ref = load()
mu = d.log10_mu_kmc.to_numpy()
sel = d.selected.to_numpy()

FH = 50.0
LM, RM, BM, TM, G = 16.5, 2.0, 11.5, 2.0, 6.0
BW1 = BW2 = 34.5
BW3 = 14.0
BH = FH - BM - TM
RMB = 21.0 if a.labels else RM
FWA = LM + BW1 + RM
FWB = LM + BW2 + G + BW3 + RMB
YL, YT = (-12.3, -2.0), range(-12, -1, 2)
YLAB = '$\\log_{10}\\mu_{zz}$ (cm$^2$ V$^{-1}$ s$^{-1}$)'

figA = plt.figure(figsize=(FWA*MM, FH*MM))
ax = figA.add_axes([LM/FWA, BM/FH, BW1/FWA, BH/FH])
ax.scatter(d.reorg[~sel], mu[~sel], s=10, color=C2, lw=0.45, edgecolor=BLACK, zorder=3)
ax.scatter(d.reorg[sel], mu[sel], s=10, color=C1, lw=0.45, edgecolor=BLACK, zorder=4)
ax.set_xlabel('$\\lambda$ (eV)'); ax.set_ylabel(YLAB)
ax.set_xticks([0.12, 0.16, 0.20])
ax.set_ylim(*YL); ax.set_yticks(YT)

figB = plt.figure(figsize=(FWB*MM, FH*MM))
bx = figB.add_axes([LM/FWB, BM/FH, BW2/FWB, BH/FH])
cx = figB.add_axes([(LM + BW2 + G)/FWB, BM/FH, BW3/FWB, BH/FH])
g = d.log10_Gc.to_numpy()
ok = ~d.upper.to_numpy()
sl, ic, r, _, _ = stats.linregress(g[ok], mu[ok])
xs = np.array([g.min() - 0.6, g.max() + 0.6])
bx.plot(xs, ic + sl*xs, ls=(0, (2.4, 1.5)), color=BLACK, lw=0.8, zorder=2)
bx.scatter(g[~sel], mu[~sel], s=10, color=C2, lw=0.45, edgecolor=BLACK, zorder=3)
bx.scatter(g[sel], mu[sel], s=10, color=C1, lw=0.45, edgecolor=BLACK, zorder=4)
bx.set_xlabel('$\\log_{10} G_c$ (s$^{-1}$)'); bx.set_ylabel(YLAB)
bx.set_xlim(*xs); bx.set_xticks([-2, 0, 2, 4, 6, 8])
print(f'G_c fit ({ok.sum()}): slope {sl:.3f}  R2 {r**2:.3f}')

pv = cx.violinplot([mu], showextrema=False, showmedians=True, widths=0.70)
for b_ in pv['bodies']:
    b_.set_facecolor(C2); b_.set_alpha(0.28)
    b_.set_edgecolor(C2); b_.set_linewidth(0.6)
pv['cmedians'].set_color(BLACK); pv['cmedians'].set_linewidth(1.0)
pv['cmedians'].set_zorder(4)

iten = np.where(sel)[0]
ys = [mu[iten], ref.log10_mu_kmc.to_numpy()]
kind = ['ten']*len(iten) + ['ref']*len(ref)
names = list(d.ea_label[iten]) + list(ref.name)
if a.labels:
    j8 = int(np.where(d.ea_label == 'EA2-3-AA3')[0][0])
    ys.append([mu[j8]]); kind.append('extra'); names.append('EA2-3-AA3')
yall = np.concatenate(ys); kind = np.array(kind)
xall = beeswarm(yall, 1.0, 0.25, YL[1] - YL[0], (BW3*PT, BH*PT), DIA)
for k, c, z in (('ten', C1, 5), ('extra', C2, 5), ('ref', GREEN, 6)):
    m_ = kind == k
    cx.scatter(xall[m_], yall[m_], s=10, color=c, lw=0.45, edgecolor=BLACK,
               zorder=z, clip_on=False)
if a.labels:
    LAB = [('EA2-1-AA3', -4.70), ('BPhen', -5.45), ('NBPhen', -6.20),
           ('BCP', -7.31), ('EA2-3-AA3', -9.31)]
    for txt, ty in LAB:
        j = names.index(txt)
        cx.annotate(txt, xy=(xall[j], yall[j]), xytext=(1.80, ty),
                    fontsize=7, va='center', ha='left', annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=BLACK,
                                    shrinkA=0, shrinkB=2.2))
cx.set_xticks([]); cx.set_xlim(0.35, 1.65)
for a_ in (bx, cx):
    a_.set_ylim(*YL); a_.set_yticks(YT)
cx.set_yticklabels([])
print(f'median of 40 {np.median(mu):.2f}  (final 10 {np.median(mu[sel]):.2f})')

save(figA, 'fig4_a', a.out)
save(figB, 'fig4_bc_labels' if a.labels else 'fig4_bc', a.out)
