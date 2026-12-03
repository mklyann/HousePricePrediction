import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

VILLES = {
    "dist_sf": (37.77, -122.42),
    "dist_la": (34.05, -118.24),
    "dist_sd": (32.72, -117.16),
}


def charger(path="data/housing.csv"):
    return pd.read_csv(path)


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def ajouter_variables(df):
    df = df.copy()
    df["pieces_par_menage"] = df["total_rooms"] / df["households"]
    df["chambres_par_piece"] = df["total_bedrooms"] / df["total_rooms"]
    df["pers_par_menage"] = df["population"] / df["households"]
    for nom, (lat, lon) in VILLES.items():
        df[nom] = distance_km(df["latitude"], df["longitude"], lat, lon)
    df["dist_grande_ville"] = df[list(VILLES)].min(axis=1)
    return df


def decouper(df):
    tranche = pd.cut(df["median_income"], bins=[0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    train, test = train_test_split(df, test_size=0.2, stratify=tranche, random_state=SEED)
    X_train = ajouter_variables(train.drop(columns="median_house_value"))
    X_test = ajouter_variables(test.drop(columns="median_house_value"))
    return X_train, X_test, train["median_house_value"], test["median_house_value"]


def preprocesseur(X):
    num = [c for c in X.columns if c != "ocean_proximity"]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    ])
