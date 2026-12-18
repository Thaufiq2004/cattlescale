"""
Train + export the two CattleScale models (one row per cow, ridge on log-weight).
  models/cattlescale_full.joblib   photos + cow details (height, age, ...)
  models/cattlescale_photo.joblib  photos only
  models/model_card.json           metrics + input ranges used by the app
Run from the repo root:  python3 scripts/train_final.py
Needs data/processed/feature_table.csv (built by `python3 scripts/run_pipeline.py train`)
and data/raw_cid.csv (CID metadata).
"""
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = "data/processed/feature_table.csv"
META = "data/raw_cid.csv"
GEO = ["bb_w", "bb_h", "bb_area", "aspect_ratio"]
META_NUM = ["height_in_inch", "age_in_year", "teeth"]
META_CAT = ["sex", "color", "breed"]
RS = 42


def cow_id(fn):
    return re.sub(r"_\d+$", "", os.path.splitext(str(fn))[0])


df = pd.read_csv(FEATURES).copy()
df["cid"] = df["image_filename"].map(cow_id)
emb_cols = [c for c in df.columns if c.startswith("emb_")]
cow = df.groupby("cid").agg(
    weight_kg=("weight_kg", "first"),
    **{c: (c, "mean") for c in GEO + emb_cols},
).reset_index()

meta = pd.read_csv(META)
meta["cid"] = meta["sku"].str.replace(r"\s+", "", regex=True)
meta = meta[["cid", "weight_in_kg"] + META_NUM + META_CAT].drop_duplicates("cid")
cow = cow.merge(meta.drop(columns="weight_in_kg"), on="cid", how="left")
y_log = np.log(cow["weight_kg"].values)
y = cow["weight_kg"].values
print(f"Cows: {len(cow)} | images: {len(df)}")


def build(use_meta):
    parts = [
        ("emb", Pipeline([("sc", StandardScaler()),
                          ("pca", PCA(n_components=32, random_state=RS))]), emb_cols),
        ("geo", StandardScaler(), GEO),
    ]
    if use_meta:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), META_NUM))
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), META_CAT))
    return Pipeline([("pre", ColumnTransformer(parts)),
                     ("reg", RidgeCV(alphas=np.logspace(-2, 3, 20)))])


os.makedirs("models", exist_ok=True)
card = {"n_cows": int(len(cow)), "sklearn_version": sklearn.__version__, "models": {}}
cv = KFold(n_splits=5, shuffle=True, random_state=RS)
for name, use_meta in (("photo", False), ("full", True)):
    pred = np.exp(cross_val_predict(build(use_meta), cow, y_log, cv=cv))
    mae, r2 = mean_absolute_error(y, pred), r2_score(y, pred)
    print(f"{name:6s} 5-fold CV on unseen cows: MAE {mae:.2f} kg | R2 {r2:.3f}")
    pipe = build(use_meta).fit(cow, y_log)
    joblib.dump({"pipeline": pipe, "emb_cols": emb_cols, "uses_metadata": use_meta},
                f"models/cattlescale_{name}.joblib")
    card["models"][name] = {"mae_kg": round(float(mae), 2), "r2": round(float(r2), 3)}

card["ranges"] = {
    "height_in": [float(meta.height_in_inch.min()), float(meta.height_in_inch.max())],
    "weight_kg": [float(y.min()), float(y.max())],
}
card["choices"] = {
    "age_in_year": sorted(float(v) for v in meta.age_in_year.dropna().unique()),
    "teeth": sorted(int(v) for v in meta.teeth.dropna().unique()),
    "sex": sorted(meta.sex.dropna().unique().tolist()),
    "color": sorted(meta.color.dropna().unique().tolist()),
    "breed": sorted(meta.breed.dropna().unique().tolist()),
}
with open("models/model_card.json", "w") as f:
    json.dump(card, f, indent=2)
print("Saved models/cattlescale_full.joblib, cattlescale_photo.joblib, model_card.json")
