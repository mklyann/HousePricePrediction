# Prédiction du prix des logements

L'objectif est de prédire le prix médian des logements d'un quartier de Californie à partir de ses caractéristiques : revenu des habitants, localisation, âge des logements, nombre de pièces, proximité de l'océan. C'est un problème de régression supervisée.

## Données

`data/housing.csv` vient du recensement californien de 1990. Il contient 20 640 quartiers décrits par 10 colonnes :

| Colonne | Description |
|---|---|
| `longitude`, `latitude` | position du quartier |
| `housing_median_age` | âge médian des logements |
| `total_rooms`, `total_bedrooms` | nombre total de pièces et de chambres |
| `population`, `households` | nombre d'habitants et de ménages |
| `median_income` | revenu médian (en dizaines de milliers de $) |
| `ocean_proximity` | proximité de l'océan (catégorie) |
| `median_house_value` | prix médian des logements, la variable à prédire |

## Démarche

Tout le travail est dans le notebook [house_price_prediction.ipynb](house_price_prediction.ipynb) :

1. Nettoyage des données : valeurs manquantes, doublons, valeurs plafonnées, valeurs extrêmes
2. Exploration et visualisation
3. Découpage train / test stratifié
4. Feature engineering : ratios par ménage et distances aux grandes villes
5. Entraînement de plusieurs modèles (régression linéaire, Ridge, KNN, arbre de décision, Random Forest, Gradient Boosting)
6. Évaluation en validation croisée (RMSE, MAE, R²) et optimisation du meilleur modèle
7. Évaluation finale sur le jeu de test, analyse des erreurs et importance des variables
8. Conclusion

## Structure

```
data/housing.csv               données
house_price_prediction.ipynb   notebook complet
requirements.txt               dépendances
```

## Outils

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter.

## Lancer le projet

```
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```
