import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from graphes_style import style, milliers, BLEU, BLEUS, TEXTE2
from preparation import charger, ajouter_variables

pd.set_option("display.width", 120)


def main():
    style()
    df = charger()
    prix = df["median_house_value"]

    print("Dimensions :", df.shape)
    print()
    print("Valeurs manquantes :")
    print(df.isna().sum()[df.isna().sum() > 0])
    print()
    print(df.describe().T[["mean", "50%", "min", "max"]].round(2))
    print()

    plafond = (prix >= 500001).sum()
    print("Quartiers au plafond de 500 001 $ : {} ({:.1f} %)".format(plafond, plafond / len(df) * 100))
    print()

    print("Prix median selon la proximite a l'ocean")
    oc = df.groupby("ocean_proximity")["median_house_value"].agg(["count", "median", "mean"]).sort_values("median")
    print(oc.round(0))
    print()

    d = ajouter_variables(df)
    print("Correlation avec le prix")
    corr = d.drop(columns="ocean_proximity").corr()["median_house_value"].drop("median_house_value")
    print(corr.sort_values(ascending=False).round(3).to_string())
    print()

    d["tranche_revenu"] = pd.cut(d["median_income"], bins=[0, 2, 3, 4, 5, 6, 8, 16])
    print("Prix median par tranche de revenu (revenu en dizaines de milliers de $)")
    print(d.groupby("tranche_revenu", observed=True)["median_house_value"].agg(["count", "median"]).round(0))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(prix, bins=60, color=BLEU, edgecolor="white", linewidth=0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(milliers))
    ax.set_title("Distribution du prix median des logements")
    ax.set_xlabel("Prix median du quartier")
    ax.set_ylabel("Nombre de quartiers")
    ax.annotate("plafond a 500 k$", xy=(500000, plafond), xytext=(380000, plafond + 150),
                color=TEXTE2, arrowprops=dict(arrowstyle="-", color=TEXTE2, lw=0.8))
    fig.savefig("graphes/distribution_prix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(df["longitude"], df["latitude"], c=prix, cmap=BLEUS, s=4, alpha=0.7, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, format=FuncFormatter(milliers))
    cb.outline.set_visible(False)
    cb.set_label("Prix median", color=TEXTE2)
    ax.set_title("Prix des logements en Californie")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)
    for nom, x, y in [("San Francisco", -122.42, 37.77), ("Los Angeles", -118.24, 34.05), ("San Diego", -117.16, 32.72)]:
        ax.annotate(nom, (x, y), xytext=(8, 4), textcoords="offset points", color=TEXTE2, fontsize=9,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    fig.savefig("graphes/carte_prix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["median_income"], prix, s=6, alpha=0.15, color=BLEU, linewidths=0)
    ax.yaxis.set_major_formatter(FuncFormatter(milliers))
    ax.set_title("Prix en fonction du revenu median du quartier")
    ax.set_xlabel("Revenu median (dizaines de milliers de $)")
    ax.set_ylabel("Prix median")
    fig.savefig("graphes/prix_vs_revenu.png")
    plt.close(fig)

    print()
    print("Graphes enregistres dans graphes/")


if __name__ == "__main__":
    main()
