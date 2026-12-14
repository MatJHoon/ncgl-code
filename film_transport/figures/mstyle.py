import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS = 9
MM = 1/25.4
PW, PH = 58.0, 50.0
W, H = PW*MM, PH*MM

C1 = '#DC4C50'
C2 = '#2B35E0'
C3 = '#FBBF7B'
C4 = '#22B5AC'
PALETTE = [C1, C2, C3, C4]

BLACK = '#000000'
BLUE, ORANGE, GREY, GRID = C2, C1, C3, C3

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    'mathtext.default': 'it',
    'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS,
    'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS,
    'axes.spines.top': True, 'axes.spines.right': True,
    'axes.spines.left': True, 'axes.spines.bottom': True,
    'axes.grid': False,
    'axes.edgecolor': BLACK, 'axes.labelcolor': BLACK, 'text.color': BLACK,
    'xtick.color': BLACK, 'ytick.color': BLACK,
    'xtick.labelcolor': BLACK, 'ytick.labelcolor': BLACK,
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
    'xtick.minor.size': 1.4, 'ytick.minor.size': 1.4,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.prop_cycle': plt.cycler(color=PALETTE),
    'legend.frameon': False, 'legend.handletextpad': 0.4,
    'legend.labelspacing': 0.28, 'legend.borderpad': 0.1,
    'legend.borderaxespad': 0.3,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})

def save(fig, name, here):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{here}/{name}.{ext}', dpi=600)
    w, h = fig.get_size_inches()
    print(f'-> {here}/{name}.png / .pdf   {w/MM:.1f} x {h/MM:.1f} mm')
