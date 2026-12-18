import os, sys, shutil, time
import pandas as pd

DRY = "--dry-run" in sys.argv
PREFIX = "mendeley_"
LABELS = "data/labels.csv"
RAW = "data/raw"
FEATURES = "data/processed/feature_table.csv"
MENDELEY_RAW = "data/mendeley_raw"
MODELS = "models"

def act(msg, fn=None):
    print(("[dry-run] " if DRY else "") + msg)
    if fn and not DRY:
        fn()

stamp = time.strftime("%Y%m%d_%H%M%S")
for p in (LABELS, FEATURES):
    if os.path.exists(p):
        act(f"backup {p}", lambda p=p: shutil.copy2(p, f"{p}.bak_{stamp}"))

df = pd.read_csv(LABELS)
mask = df["image_filename"].astype(str).str.startswith(PREFIX)
print(f"labels.csv: {len(df)} rows -> keeping {(~mask).sum()}, removing {mask.sum()}")
act("write cleaned labels.csv", lambda: df[~mask].to_csv(LABELS, index=False))

if os.path.exists(FEATURES):
    fdf = pd.read_csv(FEATURES)
    fmask = fdf["image_filename"].astype(str).str.startswith(PREFIX)
    print(f"feature_table.csv: {len(fdf)} rows -> keeping {(~fmask).sum()}, removing {fmask.sum()}")
    act("write cleaned feature_table.csv", lambda: fdf[~fmask].to_csv(FEATURES, index=False))

if os.path.isdir(RAW):
    files = [f for f in os.listdir(RAW) if f.startswith(PREFIX)]
    print(f"data/raw: {len(files)} mendeley_* images to delete")
    act("delete mendeley_* images", lambda: [os.remove(os.path.join(RAW, f)) for f in files])

if os.path.isdir(MENDELEY_RAW):
    act(f"delete folder {MENDELEY_RAW}", lambda: shutil.rmtree(MENDELEY_RAW))

if os.path.exists("scripts/ingest_mendeley.py"):
    act("delete scripts/ingest_mendeley.py", lambda: os.remove("scripts/ingest_mendeley.py"))

for m in ("weight_model.joblib", "weight_model.pkl", "weight_model.json"):
    p = os.path.join(MODELS, m)
    if os.path.exists(p):
        act(f"delete stale model {p}", lambda p=p: os.remove(p))

print("\nDry run finished, nothing changed." if DRY else "\nDone.")
