"""Figure style shared by the in-vitro RNA-seq scripts (Fig. 7f).

Source script: pubstyle.py of the in-vitro RNA-seq analysis.  Import AFTER the script's own
rcParams line; it overrides fonts, sizes, spines and makes fig.savefig(*.png) also write a
vector PDF next to it.  The original registered the Arial font files of the analysis
workstation; here the directory is taken from the environment variable RCSM_FONT_DIR (optional;
without it matplotlib falls back to Arial if installed, Liberation Sans or DejaVu Sans).
"""
import os, glob, matplotlib, matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.figure import Figure
for f in (glob.glob(os.path.join(os.environ["RCSM_FONT_DIR"], "arial*.ttf")) if os.environ.get("RCSM_FONT_DIR") else []):
    try: fm.fontManager.addfont(f)
    except Exception: pass
_names = {x.name for x in fm.fontManager.ttflist}
FONT = "Arial" if "Arial" in _names else ("Liberation Sans" if "Liberation Sans" in _names else "DejaVu Sans")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9,
    "axes.edgecolor": "black", "axes.linewidth": 0.6, "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal", "axes.titlecolor": "black",
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": False,
})
TXT = TXT2 = "black"; GRID = "#d0d0d0"
_orig = Figure.savefig
def _savefig(self, fname, *a, **k):
    _orig(self, fname, *a, **k)
    if isinstance(fname, str) and fname.endswith(".png"):
        _orig(self, fname[:-4] + ".pdf", *a, **k)
Figure.savefig = _savefig
# heatmaps: keep the full box
def box(ax):
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6); s.set_edgecolor("black")

from matplotlib.axes import Axes
_imshow = Axes.imshow
def _imshow_boxed(self, *a, **k):
    im = _imshow(self, *a, **k); box(self); return im
Axes.imshow = _imshow_boxed
