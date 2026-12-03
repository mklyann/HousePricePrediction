import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLEU = "#257de0"
ORANGE = "#f47230"
TEXTE = "#191919"
TEXTE2 = "#666666"
GRILLE = "#e7e7e7"
AXE = "#c2c2c2"

BLEUS = LinearSegmentedColormap.from_list(
    "bleus", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "text.color": TEXTE,
        "axes.edgecolor": AXE,
        "axes.labelcolor": TEXTE2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRILLE,
        "grid.linewidth": 0.8,
        "xtick.color": TEXTE2,
        "ytick.color": TEXTE2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    })


def milliers(x, _):
    return "{:,.0f} k$".format(x / 1000).replace(",", " ")
