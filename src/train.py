import os
import re
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score

from src.utils import ensure_dir


def cow_id(filename: str) -> str:
    # BLF2222_2.jpg -> BLF2222
    name = os.path.splitext(str(filename))[0]
    return re.sub(r"_\d+$", "", name)


def make_model(random_state):
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_depth=6,
        l2_regularization=1.0, random_state=random_state,
    )


def train_models(config: dict):
    feature_table_path = os.path.join(config["paths"]["processed_dir"], "feature_table.csv")

    if os.path.exists(feature_table_path):
        print(f"Loading feature table from {feature_table_path}...")
        feature_df = pd.read_csv(feature_table_path)
    else:
        print("Feature table not found. Extracting features from scratch...")
        from src.embeddings import extract_deep_features
        feature_df = extract_deep_features(config)
        ensure_dir(config["paths"]["processed_dir"])
        feature_df.to_csv(feature_table_path, index=False)

    emb_cols = [c for c in feature_df.columns if c.startswith("emb_")]
    X = feature_df[emb_cols].values
    y = feature_df["weight_kg"].values
    groups = feature_df["image_filename"].map(cow_id).values

    print(f"Images: {len(feature_df)} | Unique cows: {len(set(groups))}")

    test_size = config["training"]["test_size"]
    rs = config["training"]["random_state"]

    # 1) Held-out test split, grouped by cow (no cow in both sets)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
    tr, te = next(gss.split(X, y, groups))
    assert not (set(groups[tr]) & set(groups[te])), "cow leaked across split!"

    model = make_model(rs)
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    print(f"\nGrouped hold-out ({len(set(groups[te]))} unseen cows):")
    print(f"  -> MAE: {mean_absolute_error(y[te], pred):.2f} kg")
    print(f"  -> R^2: {r2_score(y[te], pred):.3f}")

    # 2) 5-fold grouped CV (more reliable than a single split)
    cv_pred = cross_val_predict(make_model(rs), X, y, groups=groups, cv=GroupKFold(n_splits=5))
    print("\n5-fold grouped CV (all cows, each predicted while unseen):")
    print(f"  -> MAE: {mean_absolute_error(y, cv_pred):.2f} kg")
    print(f"  -> R^2: {r2_score(y, cv_pred):.3f}")

    # Final model: fit on all data for deployment
    final_model = make_model(rs)
    final_model.fit(X, y)
    ensure_dir(config["paths"]["models_dir"])
    model_path = os.path.join(config["paths"]["models_dir"], "weight_model.joblib")
    joblib.dump(final_model, model_path)
    print(f"\nModel saved to {model_path}")
    return final_model, None
