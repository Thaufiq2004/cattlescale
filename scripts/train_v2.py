import os, re
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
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

# ---- combine views per cow ----
df = pd.read_csv(FEATURES).copy()
df["cid"] = df["image_filename"].map(cow_id)
emb_cols = [c for c in df.columns if c.startswith("emb_")]
cow = df.groupby("cid").agg(
    weight_kg=("weight_kg", "first"),
    **{c: (c, "mean") for c in GEO + emb_cols},
).reset_index()

# ---- join metadata ----
meta = pd.read_csv(META)
meta["cid"] = meta["sku"].str.replace(r"\s+", "", regex=True)
meta = meta[["cid"] + META_NUM + META_CAT].drop_duplicates("cid")
cow = cow.merge(meta, on="cid", how="left")
print(f"Cows: {len(cow)} (images: {len(df)}), missing metadata: {cow['height_in_inch'].isna().sum()}")

y = cow["weight_kg"].values
y_log = np.log(y)

def build(kind, use_geo, use_meta):
    parts = [("emb", Pipeline([("sc", StandardScaler()),
                               ("pca", PCA(n_components=32, random_state=RS))]), emb_cols)]
    if use_geo:
        parts.append(("geo", StandardScaler(), GEO))
    if use_meta:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), META_NUM))
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), META_CAT))
    pre = ColumnTransformer(parts)
    if kind == "ridge":
        reg = RidgeCV(alphas=np.logspace(-2, 3, 20))
    else:
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_depth=4,
                                            l2_regularization=1.0, random_state=RS)
    return Pipeline([("pre", pre), ("reg", reg)])

configs = [
    ("embeddings only", False, False),
    ("+ geometry", True, False),
    ("+ metadata (no geometry)", False, True),
    ("+ geometry + metadata", True, True),
]

# one row per cow -> plain KFold is already grouped by cow
cv = KFold(n_splits=5, shuffle=True, random_state=RS)
results = []
print("\n5-fold CV on unseen cows:")
print(f"{'features':28s}{'model':8s}{'MAE':>8s}{'R2':>8s}")
for name, geo, met in configs:
    for kind in ("ridge", "hgb"):
        pred = np.exp(cross_val_predict(build(kind, geo, met), cow, y_log, cv=cv))
        mae, r2 = mean_absolute_error(y, pred), r2_score(y, pred)
        results.append((name, kind, mae, r2, geo, met))
        print(f"{name:28s}{kind:8s}{mae:8.2f}{r2:8.3f}")

best = min(results, key=lambda r: r[2])
print(f"\nBest: {best[0]} / {best[1]}  MAE={best[2]:.2f} kg  R2={best[3]:.3f}")

final = build(best[1], best[4], best[5]).fit(cow, y_log)
os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": final, "uses_geometry": best[4], "uses_metadata": best[5],
             "log_target": True, "emb_cols": emb_cols}, "models/weight_model_v2.joblib")
print("Saved models/weight_model_v2.joblib")
