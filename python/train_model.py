"""
AI Rescue Truck - fire severity model training
Dataset: Zenodo 6616632 (SB112 smart-building sensors, Maltezos et al. 2022, CC-BY 4.0)

Put flame_sensor.xlsx and smoke_sensor.xlsx inside a folder called  data/
Run:   python train_model.py
Output: fire_model.joblib + plots in  results/

HOW THE LABELS ARE MADE (important, explain this in your report):
The dataset has NO severity labels. Each sheet only has: datetime, sensor type, unit, value.
Days 08-10/03 are normal background; on 11/03 the authors physically triggered the sensors.
So we (1) measure how far each reading deviates from the quiet-days baseline,
(2) scale that deviation to 0..1, and (3) bin it:  0 = no fire, 1 = small fire, 2 = large fire.
The thresholds are our own design choice (see --small / --large).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

FEATURES = ["flame_norm", "smoke_norm"]      # only what the truck really has
LABEL_NAMES = {0: "No fire", 1: "Small fire", 2: "Large fire"}


def load_sensor(path, bin_seconds):
    """Read every sheet; col 0 = datetime, col 3 = value. Returns a time-binned Series."""
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    parts = []
    for name, df in sheets.items():
        if df.shape[1] < 4:
            continue
        d = pd.DataFrame({
            "t": pd.to_datetime(df.iloc[:, 0], errors="coerce", format="ISO8601", utc=True),
            "v": pd.to_numeric(df.iloc[:, 3], errors="coerce"),
        }).dropna()
        parts.append(d)
    if not parts:
        sys.exit(f"Could not read any data from {path}. Check the file has 4 columns.")
    d = pd.concat(parts).sort_values("t")
    print(f"  {os.path.basename(path)}: {len(d)} rows, {d.t.min()} -> {d.t.max()}, "
          f"value min/median/max = {d.v.min():.2f}/{d.v.median():.2f}/{d.v.max():.2f}")
    return d.set_index("t")["v"].resample(f"{bin_seconds}s").mean()


def deviation(series, baseline):
    """How far a reading is from normal, after ignoring normal noise."""
    med = baseline.median()
    mad = 1.4826 * (baseline - med).abs().median()
    return ((series - med).abs() - 3 * mad).clip(lower=0), med, mad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--bin", type=int, default=10, help="seconds per sample")
    ap.add_argument("--small", type=float, default=0.30, help="score above this = small fire")
    ap.add_argument("--large", type=float, default=0.65, help="score above this = large fire")
    ap.add_argument("--truck-csv", default=None,
                    help="optional CSV from the truck (columns flame_norm,smoke_norm,label) to add real data")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    print("Loading dataset...")
    flame = load_sensor(os.path.join(a.data, "flame_sensor.xlsx"), a.bin)
    smoke = load_sensor(os.path.join(a.data, "smoke_sensor.xlsx"), a.bin)
    df = pd.concat({"flame": flame, "smoke": smoke}, axis=1).ffill(limit=3).dropna()
    print(f"Merged samples: {len(df)}")

    # baseline = all days before the last day (the day the sensors were triggered)
    last_day = df.index.normalize().max()
    base = df[df.index < last_day]
    if len(base) < 100:
        print("WARNING: little/no data before the trigger day, using whole dataset as baseline")
        base = df
    trig = df[df.index >= last_day]

    out = pd.DataFrame(index=df.index)
    for s in ["flame", "smoke"]:
        dev, med, mad = deviation(df[s], base[s])
        tdev = dev[df.index >= last_day]
        scale = tdev.max() if tdev.max() > 0 else max(dev.max(), 1e-6)
        if s == "smoke":      # smoke spans 15 -> 1000+ ppm, so use a log scale (same on the truck)
            out[s + "_norm"] = (np.log1p(dev) / np.log1p(scale)).clip(0, 1)
        else:
            out[s + "_norm"] = (dev / scale).clip(0, 1)
        print(f"  {s}: baseline median={med:.2f}, noise MAD={mad:.2f}, full-scale deviation={scale:.2f}")

    score = out[FEATURES].max(axis=1)
    out["label"] = np.select([score >= a.large, score >= a.small], [2, 1], default=0)

    if a.truck_csv and os.path.exists(a.truck_csv):
        t = pd.read_csv(a.truck_csv)[FEATURES + ["label"]]
        t.index = pd.date_range("2030-01-01", periods=len(t), freq=f"{a.bin}s")
        out.index = out.index.tz_localize(None)
        out = pd.concat([out, t])
        print(f"Added {len(t)} real truck samples")

    print("\nClass counts:\n", out["label"].map(LABEL_NAMES).value_counts())
    if out["label"].nunique() < 2:
        sys.exit("Only one class found - lower --small/--large or check the files.")

    X, y = out[FEATURES].values, out["label"].values
    # split by 2-minute time blocks so neighbouring (near-identical) samples never sit in both sets
    groups = pd.factorize(out.index.floor("1min"))[0]
    for seed in range(42, 80):
        tr, te = next(GroupShuffleSplit(test_size=0.3, random_state=seed).split(X, y, groups))
        if len(set(y[tr])) == len(set(y)) and len(set(y[te])) == len(set(y)):
            break
    else:
        print("WARNING: could not get every class in both train and test sets")

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                                class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }
    rows = []
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        acc, f1 = accuracy_score(y[te], p), f1_score(y[te], p, average="macro")
        rows.append((name, acc, f1))
        print(f"\n===== {name} =====  accuracy={acc:.4f}  macro-F1={f1:.4f}")
        labs = sorted(set(y))
        print(classification_report(y[te], p, labels=labs,
                                    target_names=[LABEL_NAMES[i] for i in labs], zero_division=0))
        cm = confusion_matrix(y[te], p, labels=labs)
        ConfusionMatrixDisplay(cm, display_labels=[LABEL_NAMES[i] for i in labs]).plot(cmap="Blues")
        plt.title(name); plt.tight_layout()
        plt.savefig(f"results/confusion_{name.replace(' ', '_')}.png", dpi=150); plt.close()

    res = pd.DataFrame(rows, columns=["model", "accuracy", "macro_f1"])
    res.to_csv("results/model_comparison.csv", index=False)
    res.set_index("model").plot.bar(rot=0, ylim=(0, 1.05))
    plt.title("Model comparison"); plt.tight_layout(); plt.savefig("results/model_comparison.png", dpi=150)
    plt.close()

    rf = models["Random Forest"]
    print("\nRandom Forest feature importance:",
          dict(zip(FEATURES, np.round(rf.feature_importances_, 3))))

    # cross-validation by time block: more trustworthy than one split because fire events are rare
    from sklearn.model_selection import GroupKFold, cross_val_score
    print("\n5-fold grouped cross-validation (macro-F1):")
    for name, m in models.items():
        sc = cross_val_score(m, X, y, groups=groups, cv=GroupKFold(n_splits=5), scoring="f1_macro")
        print(f"  {name:14s} {sc.mean():.3f} +/- {sc.std():.3f}")

    # final model: retrain the Random Forest on all data and save
    rf.fit(X, y)
    joblib.dump({"model": rf, "features": FEATURES, "labels": LABEL_NAMES}, "fire_model.joblib")
    print("\nSaved fire_model.joblib and results/ folder.")


if __name__ == "__main__":
    main()
