# Prédiction du prix des logements

L'objectif est de prédire le prix médian des logements d'un quartier de Californie à partir de ses caractéristiques : revenu des habitants, localisation, âge des logements, nombre de pièces, proximité de l'océan.

Tout le travail est dans le notebook [house_price_prediction.ipynb](house_price_prediction.ipynb), exécuté avec ses résultats et ses graphes.

## Contenu du notebook

1. Chargement et premier regard sur les données
2. Nettoyage : valeurs manquantes, doublons, prix plafonnés, valeurs extrêmes
3. Exploration : distribution des prix, carte, lien avec le revenu
4. Découpage train / test stratifié par tranche de revenu
5. Feature engineering : ratios par ménage et distances aux grandes villes
6. Comparaison de 7 modèles en validation croisée (RMSE, MAE, R²)
7. Optimisation du meilleur modèle
8. Évaluation finale sur le jeu de test
9. Analyse des erreurs et importance des variables
10. Conclusion et limites

## Données

`data/housing.csv` vient du recensement californien de 1990 : 20 640 quartiers et 10 colonnes. 207 quartiers n'ont pas de nombre de chambres et les prix sont plafonnés à 500 001 $ (4,7 % des quartiers).

## Résultats

Validation croisée à 5 folds sur le train :

| Modèle | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (moyenne) | 115 699 $ | 91 302 $ | 0,000 |
| Régression linéaire | 67 401 $ | 48 066 $ | 0,660 |
| Ridge | 67 398 $ | 48 068 $ | 0,661 |
| Arbre de décision | 60 986 $ | 39 621 $ | 0,722 |
| KNN | 59 317 $ | 39 525 $ | 0,737 |
| Random Forest | 48 444 $ | 31 146 $ | 0,825 |
| Gradient Boosting (HGB) | 46 443 $ | 30 645 $ | 0,839 |

Le Gradient Boosting, une fois optimisé, obtient sur le jeu de test :

| RMSE | MAE | R² |
|---|---|---|
| 43 126 $ | 28 384 $ | 0,857 |

Il explique environ 86 % de la variance des prix, avec une erreur médiane de 17 700 $ (environ 10 % du prix). Les variables les plus importantes sont le revenu et la localisation. La plus grosse source d'erreur vient des quartiers plafonnés à 500 k$, où le RMSE double.

## Lancer le projet

```
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

Le notebook tourne en un peu plus d'une minute.
