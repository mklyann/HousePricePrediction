# Prédiction du prix des logements

L'objectif est de prédire le prix médian des logements d'un quartier de Californie à partir de ses caractéristiques : revenu des habitants, localisation, âge des logements, nombre de pièces, proximité de l'océan...

## Données

`data/housing.csv` vient du recensement californien de 1990. Il contient 20 640 quartiers et 10 colonnes. Deux points à avoir en tête :
- 207 quartiers n'ont pas de nombre de chambres
- les prix sont plafonnés à 500 001 $, ce qui touche 965 quartiers (4,7 %)

## Lancer le projet

```
pip install -r requirements.txt
python exploration.py
python modeles.py
```

`modeles.py` tourne en 3 minutes environ. Les résultats sont recopiés dans `resultats.txt` et les graphes sont enregistrés dans `graphes/`.

## Exploration

Le revenu médian est de loin la variable la plus liée au prix (corrélation de 0,69) : on passe de 93 k$ pour les quartiers les plus pauvres à plus de 335 k$ pour les plus riches ([prix_vs_revenu.png](graphes/prix_vs_revenu.png)). L'emplacement joue énormément aussi. Les quartiers à l'intérieur des terres valent en moyenne deux fois moins que ceux près de la côte (108 k$ contre 215 à 234 k$ en médiane), et les prix les plus élevés se concentrent autour de San Francisco et de Los Angeles ([carte_prix.png](graphes/carte_prix.png)). On voit aussi très bien le pic artificiel à 500 k$ dû au plafond ([distribution_prix.png](graphes/distribution_prix.png)).

## Préparation

Le découpage est en 80/20, stratifié par tranche de revenu pour garder la même répartition dans le train et le test. J'ai ajouté quelques variables : pièces par ménage, chambres par pièce, personnes par ménage, et la distance à San Francisco, Los Angeles et San Diego (plus la distance à la plus proche des trois). Côté traitement, les chambres manquantes sont remplacées par la médiane du train, le reste est standardisé et la proximité de l'océan est passée en one-hot.

La distance à la grande ville la plus proche s'est révélée être la 2e variable la plus corrélée au prix (-0,42), devant toutes les variables d'origine sauf le revenu.

## Modèles

RMSE en validation croisée à 5 folds :

| Modèle | RMSE |
|---|---|
| Baseline (moyenne) | 115 699 $ |
| Régression linéaire | 67 401 $ |
| Arbre de décision | 60 986 $ |
| KNN | 59 317 $ |
| Random Forest | 48 444 $ |
| Gradient Boosting (HGB) | 46 443 $ |

Le gradient boosting arrive devant, et en plus il tourne en 2 secondes contre plus d'une minute pour la Random Forest. J'ai optimisé ses paramètres avec un RandomizedSearch, ce qui le fait descendre à 45 151 $ en validation croisée.

Sur le jeu de test (4 128 quartiers) :

| Modèle | RMSE | MAE | R² |
|---|---|---|---|
| Régression linéaire | 65 460 $ | 47 886 $ | 0,671 |
| Random Forest | 46 433 $ | 30 140 $ | 0,835 |
| HGB optimisé | 43 126 $ | 28 384 $ | 0,857 |

Le modèle retenu explique donc environ 86 % de la variance des prix. L'erreur médiane est de 17 700 $, soit environ 10 % du prix ([predit_vs_reel.png](graphes/predit_vs_reel.png)).

La plus grosse source d'erreur, ce sont les quartiers plafonnés : le RMSE monte à 81 000 $ sur ces quartiers, contre 40 500 $ sur les autres. C'est logique, le vrai prix peut être bien au-dessus de 500 k$ et le modèle n'a aucun moyen de le savoir.

Pour l'importance des variables, j'ai utilisé l'importance par permutation ([importance_variables.png](graphes/importance_variables.png)). Le revenu arrive largement en tête, puis la latitude et la longitude, les personnes par ménage et la proximité de l'océan. Ce qui m'a surpris, c'est que le modèle se sert davantage des coordonnées brutes que de mes distances aux grandes villes. Avec les arbres, il arrive à reconstruire lui-même les zones chères.

## Limites et pistes

- Les données datent de 1990 et décrivent des quartiers, pas des logements individuels. Le modèle n'est donc pas utilisable tel quel aujourd'hui.
- Le plafond à 500 k$ fausse les prédictions en haut de gamme. On pourrait retirer ces quartiers ou utiliser un modèle adapté aux données censurées.
- Prédire le log du prix pourrait réduire le poids des erreurs sur les quartiers chers.
- Refaire le même travail sur des données françaises (DVF) serait plus parlant.
