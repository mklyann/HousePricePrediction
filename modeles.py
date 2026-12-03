import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from graphes_style import style, milliers, BLEU, ORANGE, TEXTE2
from preparation import charger, decouper, preprocesseur, SEED

warnings.filterwarnings("ignore")


def main():
    style()
    df = charger()
    X_train, X_test, y_train, y_test = decouper(df)
    print("Train :", X_train.shape, " Test :", X_test.shape)
    print()

    out = []

    def p(s=""):
        print(s)
        out.append(s)

    modeles = {
        "Baseline (moyenne)": DummyRegressor(),
        "Regression lineaire": LinearRegression(),
        "KNN (k=10)": KNeighborsRegressor(n_neighbors=10),
        "Arbre de decision": DecisionTreeRegressor(max_depth=10, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED),
        "Gradient Boosting (HGB)": HistGradientBoostingRegressor(random_state=SEED),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    p("Validation croisee 5 folds sur le train (RMSE en $)")
    for nom, m in modeles.items():
        pipe = make_pipeline(preprocesseur(X_train), m)
        t = time.time()
        s = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        p("  {:<26} {:>8.0f}  (+/- {:.0f})   {:.1f} s".format(nom, s.mean(), s.std(), time.time() - t))
    p()

    params = {
        "histgradientboostingregressor__learning_rate": [0.03, 0.05, 0.1],
        "histgradientboostingregressor__max_iter": [300, 600, 1000],
        "histgradientboostingregressor__max_leaf_nodes": [15, 31, 63],
        "histgradientboostingregressor__min_samples_leaf": [10, 20, 50],
        "histgradientboostingregressor__l2_regularization": [0, 0.1, 1.0],
    }
    pipe = make_pipeline(preprocesseur(X_train), HistGradientBoostingRegressor(random_state=SEED))
    rs = RandomizedSearchCV(pipe, params, n_iter=25, cv=cv, scoring="neg_root_mean_squared_error",
                            random_state=SEED, n_jobs=-1)
    rs.fit(X_train, y_train)
    best = {k.split("__")[1]: v for k, v in rs.best_params_.items()}
    p("RandomizedSearch HGB : RMSE CV = {:.0f} avec {}".format(-rs.best_score_, best))
    p()

    finaux = {
        "Regression lineaire": make_pipeline(preprocesseur(X_train), LinearRegression()).fit(X_train, y_train),
        "Random Forest": make_pipeline(preprocesseur(X_train), modeles["Random Forest"]).fit(X_train, y_train),
        "HGB optimise": rs.best_estimator_,
    }

    p("Resultats sur le jeu de test ({} quartiers)".format(len(X_test)))
    p("  {:<22} {:>8} {:>8} {:>7}".format("modele", "RMSE", "MAE", "R2"))
    for nom, m in finaux.items():
        pred = m.predict(X_test)
        p("  {:<22} {:>8.0f} {:>8.0f} {:>7.3f}".format(
            nom, np.sqrt(mean_squared_error(y_test, pred)), mean_absolute_error(y_test, pred), r2_score(y_test, pred)))
    p()

    modele = rs.best_estimator_
    pred = pd.Series(modele.predict(X_test), index=y_test.index)
    err = (pred - y_test).abs()
    p("Erreur absolue HGB : mediane {:.0f} $, 90e percentile {:.0f} $".format(err.median(), err.quantile(0.9)))
    p("Erreur relative mediane : {:.1f} %".format((err / y_test).median() * 100))
    cap = y_test >= 500001
    p("RMSE hors quartiers plafonnes : {:.0f} $ / sur les plafonnes : {:.0f} $".format(
        np.sqrt(mean_squared_error(y_test[~cap], pred[~cap])), np.sqrt(mean_squared_error(y_test[cap], pred[cap]))))
    p()

    zones = X_test["ocean_proximity"]
    p("RMSE par zone")
    for z in sorted(zones.unique()):
        masque = zones == z
        p("  {:<12} n={:<5} {:.0f}".format(z, masque.sum(), np.sqrt(mean_squared_error(y_test[masque], pred[masque]))))
    p()

    imp = permutation_importance(modele, X_test, y_test, n_repeats=5, random_state=SEED,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False)
    p("Importance par permutation (hausse du RMSE en $ quand on melange la variable)")
    for k, v in imp.items():
        p("  {:<20} {:>8.0f}".format(k, v))

    with open("resultats.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_test, pred, s=6, alpha=0.25, color=BLEU, linewidths=0)
    ax.plot([0, 520000], [0, 520000], color=ORANGE, lw=2)
    ax.set_xlim(0, 520000)
    ax.set_ylim(0, 620000)
    ax.xaxis.set_major_formatter(FuncFormatter(milliers))
    ax.yaxis.set_major_formatter(FuncFormatter(milliers))
    ax.set_title("Prix predit vs prix reel (jeu de test)")
    ax.set_xlabel("Prix reel")
    ax.set_ylabel("Prix predit")
    ax.annotate("prediction parfaite", xy=(430000, 430000), xytext=(250000, 520000), color=TEXTE2,
                arrowprops=dict(arrowstyle="-", color=TEXTE2, lw=0.8))
    fig.savefig("graphes/predit_vs_reel.png")
    plt.close(fig)

    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(top.index, top.values, color=BLEU, height=0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(milliers))
    ax.grid(axis="y", visible=False)
    ax.set_title("Variables les plus utiles au modele")
    ax.set_xlabel("Hausse de l'erreur (RMSE) quand la variable est melangee")
    fig.savefig("graphes/importance_variables.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
