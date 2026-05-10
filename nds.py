"""
UNSW-NB15 — IDS Pipeline (5 Classes, 4 Models)
================================================
Final version for the paper. Drops the 1D-CNN (failed on tabular data).

Models:
  1. XGBoost
  2. LightGBM
  3. Random Forest
  4. Deep MLP

Place this in the same folder as:
    UNSW_NB15_training-set.csv
    UNSW_NB15_testing-set.csv

Install deps (one time):
    pip install scikit-learn xgboost lightgbm imbalanced-learn tensorflow \
                pandas numpy matplotlib seaborn

Run:
    python testnds3.py

Outputs:
    - Printed metrics (paste this back to me)
    - figures/fig1_class_distribution.png
    - figures/fig2_confusion_matrices.png
    - figures/fig3_perclass_recall.png
    - figures/fig4_perclass_f1.png      (NEW — useful for the paper)
    - figures/fig5_overall_metrics.png
    - figures/fig6_feature_importance.png
    - figures/fig7_nn_training.png
    - figures/fig8_model_ranking.png

Runtime: ~2 min on CPU.
"""

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")
np.random.seed(42)

from sklearn.preprocessing  import LabelEncoder, MinMaxScaler
from sklearn.ensemble       import RandomForestClassifier
from sklearn.metrics        import (classification_report, accuracy_score,
                                    confusion_matrix, f1_score,
                                    precision_score, recall_score)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
tf.random.set_seed(42)

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

# ─────────────────────────────────────────────────────────────────
#  1. LOAD & FILTER
# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("  UNSW-NB15 — 5-Class IDS (4 Models)")
print("=" * 60)

train_df = pd.read_csv("UNSW_NB15_testing-set.csv")
test_df  = pd.read_csv("UNSW_NB15_training-set.csv")
train_df["attack_cat"] = train_df["attack_cat"].str.strip()
test_df ["attack_cat"] = test_df ["attack_cat"].str.strip()

KEEP = {"Normal", "Generic", "Exploits", "DoS", "Reconnaissance"}
train_df = train_df[train_df["attack_cat"].isin(KEEP)].reset_index(drop=True)
test_df  = test_df [test_df ["attack_cat"].isin(KEEP)].reset_index(drop=True)

CLASS_NAMES = sorted(KEEP)
n_classes   = len(CLASS_NAMES)

print(f"\nClasses: {CLASS_NAMES}")
print(f"Train: {len(train_df):,}  |  Test: {len(test_df):,}")
print("\nTrain distribution:")
for c in CLASS_NAMES:
    print(f"  {c:<20s} {(train_df['attack_cat']==c).sum():>8,}")
print("\nTest distribution:")
for c in CLASS_NAMES:
    print(f"  {c:<20s} {(test_df['attack_cat']==c).sum():>8,}")

train_df = train_df.drop("id", axis=1)
test_df  = test_df.drop("id", axis=1)

# ─────────────────────────────────────────────────────────────────
#  2. PREPROCESSING
# ─────────────────────────────────────────────────────────────────
print("\n--- Preprocessing ---")

for col in ["proto", "service", "state"]:
    le = LabelEncoder()
    le.fit(pd.concat([train_df[col].astype(str), test_df[col].astype(str)]))
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df [col] = le.transform(test_df [col].astype(str))

feature_cols = [c for c in train_df.columns if c not in ("attack_cat", "label")]
n_feat = len(feature_cols)

X_train = train_df[feature_cols].values
X_test  = test_df [feature_cols].values

le_y    = LabelEncoder().fit(CLASS_NAMES)
y_train = le_y.transform(train_df["attack_cat"])
y_test  = le_y.transform(test_df ["attack_cat"])

scaler  = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("Applying SMOTE ...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_sm, y_sm = smote.fit_resample(X_train, y_train)
before = pd.Series(y_train).value_counts().sort_index()
after  = pd.Series(y_sm).value_counts().sort_index()
print(f"  Before: {dict(zip(CLASS_NAMES, before.values))}")
print(f"  After:  {dict(zip(CLASS_NAMES, after.values))}")

# ─────────────────────────────────────────────────────────────────
#  3. TRAIN MODELS
# ─────────────────────────────────────────────────────────────────
print("\n[1/4] Training XGBoost ...")
t = time.time()
xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=7, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, tree_method="hist", n_jobs=-1,
)
xgb_model.fit(X_sm, y_sm)
print(f"  done ({time.time()-t:.1f}s)")

print("[2/4] Training LightGBM ...")
t = time.time()
lgb_model = lgb.LGBMClassifier(
    n_estimators=200, max_depth=7, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbose=-1,
)
lgb_model.fit(X_sm, y_sm)
print(f"  done ({time.time()-t:.1f}s)")

print("[3/4] Training Random Forest ...")
t = time.time()
rf_model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
rf_model.fit(X_sm, y_sm)
print(f"  done ({time.time()-t:.1f}s)")

print("[4/4] Training Deep MLP ...")
t = time.time()
inp = layers.Input(shape=(n_feat,))
x   = layers.Dense(256, activation="relu")(inp)
x   = layers.BatchNormalization()(x)
x   = layers.Dropout(0.3)(x)
x   = layers.Dense(128, activation="relu")(x)
x   = layers.BatchNormalization()(x)
x   = layers.Dropout(0.2)(x)
x   = layers.Dense(64, activation="relu")(x)
out = layers.Dense(n_classes, activation="softmax")(x)
mlp = Model(inp, out)
mlp.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
h_mlp = mlp.fit(X_sm, y_sm, epochs=30, batch_size=2048,
                validation_split=0.1, callbacks=[es], verbose=0)
print(f"  done ({time.time()-t:.1f}s)")

# ─────────────────────────────────────────────────────────────────
#  4. PREDICTIONS & METRICS
# ─────────────────────────────────────────────────────────────────
MODEL_ORDER = ["XGBoost", "LightGBM", "Random Forest", "Deep MLP"]
PALETTE = {"XGBoost": "#4472C4", "LightGBM": "#ED7D31",
           "Random Forest": "#A9D18E", "Deep MLP": "#C00000"}

predictions = {
    "XGBoost":       xgb_model.predict(X_test),
    "LightGBM":      lgb_model.predict(X_test),
    "Random Forest": rf_model.predict(X_test),
    "Deep MLP":      np.argmax(mlp.predict(X_test, verbose=0), axis=1),
}

all_metrics, per_class_recall, per_class_f1 = {}, {}, {}
for name in MODEL_ORDER:
    p = predictions[name]
    all_metrics[name] = {
        "Accuracy":  accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, average="weighted", zero_division=0),
        "Recall":    recall_score(y_test, p, average="weighted", zero_division=0),
        "F1":        f1_score(y_test, p, average="weighted", zero_division=0),
    }
    per_class_recall[name] = recall_score(y_test, p, average=None,
                                          labels=range(n_classes), zero_division=0)
    per_class_f1[name]     = f1_score(y_test, p, average=None,
                                      labels=range(n_classes), zero_division=0)

# ─────────────────────────────────────────────────────────────────
#  5. PRINT RESULTS  (paste THIS back to me)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  RESULTS — UNSW-NB15 (5 Classes)")
print("=" * 70)
print(f"  {'Model':<18} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("  " + "-" * 60)
for name in MODEL_ORDER:
    m = all_metrics[name]
    print(f"  {name:<18} {m['Accuracy']:>10.4f} {m['Precision']:>10.4f} "
          f"{m['Recall']:>10.4f} {m['F1']:>10.4f}")

print("\n  PER-CLASS RECALL")
print("  " + "-" * 88)
print(f"  {'Model':<18}" + "".join(f"{c:>14}" for c in CLASS_NAMES))
for name in MODEL_ORDER:
    vals = "".join(f"{v:>14.4f}" for v in per_class_recall[name])
    print(f"  {name:<18}{vals}")

print("\n  PER-CLASS F1")
print("  " + "-" * 88)
print(f"  {'Model':<18}" + "".join(f"{c:>14}" for c in CLASS_NAMES))
for name in MODEL_ORDER:
    vals = "".join(f"{v:>14.4f}" for v in per_class_f1[name])
    print(f"  {name:<18}{vals}")

print("\n  CLASSIFICATION REPORTS")
for name in MODEL_ORDER:
    print(f"\n  ── {name} ──")
    print(classification_report(y_test, predictions[name],
                                 target_names=CLASS_NAMES, zero_division=0))

# ─────────────────────────────────────────────────────────────────
#  6. FIGURES
# ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# FIG 1 — class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
before_c = [int(np.sum(y_train == i)) for i in range(n_classes)]
after_c  = [int(np.sum(y_sm    == i)) for i in range(n_classes)]
bar_colors = ["#4472C4", "#ED7D31", "#A9D18E", "#FFC000", "#C00000"]
for ax, counts, ttl in zip(axes, [before_c, after_c], ["Before SMOTE", "After SMOTE"]):
    bars = ax.bar(CLASS_NAMES, counts, color=bar_colors, edgecolor="white", width=0.6)
    ax.set_title(ttl, fontweight="bold"); ax.set_ylabel("Samples")
    ax.tick_params(axis="x", rotation=25)
    for bar, v in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+800,
                f"{v:,}", ha="center", va="bottom", fontsize=8, fontweight="bold")
fig.suptitle("UNSW-NB15 Class Distribution", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_class_distribution.png"); plt.close()
print("\nSaved fig1")

# FIG 2 — confusion matrices (2x2)
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, name in zip(axes.flat, MODEL_ORDER):
    cm = confusion_matrix(y_test, predictions[name], labels=range(n_classes))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, vmin=0, vmax=1, linewidths=0.5, linecolor="white")
    ax.set_title(name, fontweight="bold", fontsize=12)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("Normalised Confusion Matrices — UNSW-NB15",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_confusion_matrices.png"); plt.close()
print("Saved fig2")

# FIG 3 — per-class recall
fig, ax = plt.subplots(figsize=(13, 5.5))
n_m = len(MODEL_ORDER); xs = np.arange(n_classes); bw = 0.78/n_m
for i, name in enumerate(MODEL_ORDER):
    offset = (i - n_m/2 + 0.5) * bw
    ax.bar(xs + offset, per_class_recall[name], bw,
           label=name, color=PALETTE[name], edgecolor="white")
ax.set_xticks(xs); ax.set_xticklabels(CLASS_NAMES, fontweight="bold")
ax.set_ylabel("Recall", fontweight="bold"); ax.set_ylim(0, 1.12)
ax.set_title("Per-Class Recall Comparison", fontweight="bold")
ax.axhline(1.0, color="grey", linestyle=":")
ax.legend(); ax.grid(axis="y", alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_perclass_recall.png"); plt.close()
print("Saved fig3")

# FIG 4 — per-class F1
fig, ax = plt.subplots(figsize=(13, 5.5))
for i, name in enumerate(MODEL_ORDER):
    offset = (i - n_m/2 + 0.5) * bw
    ax.bar(xs + offset, per_class_f1[name], bw,
           label=name, color=PALETTE[name], edgecolor="white")
ax.set_xticks(xs); ax.set_xticklabels(CLASS_NAMES, fontweight="bold")
ax.set_ylabel("F1-Score", fontweight="bold"); ax.set_ylim(0, 1.12)
ax.set_title("Per-Class F1 Comparison", fontweight="bold")
ax.axhline(1.0, color="grey", linestyle=":")
ax.legend(); ax.grid(axis="y", alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_perclass_f1.png"); plt.close()
print("Saved fig4")

# FIG 5 — overall metrics
fig, ax = plt.subplots(figsize=(12, 5))
mets = ["Accuracy", "Precision", "Recall", "F1"]
xs = np.arange(len(mets)); bw = 0.78/n_m
for i, name in enumerate(MODEL_ORDER):
    vals = [all_metrics[name][m] for m in mets]
    offset = (i - n_m/2 + 0.5) * bw
    ax.bar(xs + offset, vals, bw, label=name,
           color=PALETTE[name], edgecolor="white")
    for j, v in enumerate(vals):
        ax.text(xs[j] + offset, v + 0.005, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(xs); ax.set_xticklabels(mets, fontweight="bold")
ax.set_ylabel("Score", fontweight="bold"); ax.set_ylim(0.75, 1.0)
ax.set_title("Overall Performance Comparison", fontweight="bold")
ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_overall_metrics.png"); plt.close()
print("Saved fig5")

# FIG 6 — feature importance (XGBoost top 20)
importances = xgb_model.feature_importances_
top20 = np.argsort(importances)[-20:]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(range(20), importances[top20], color="#4472C4", edgecolor="white")
ax.set_yticks(range(20))
ax.set_yticklabels([feature_cols[i] for i in top20], fontsize=9)
ax.set_xlabel("Feature Importance (Gain)", fontweight="bold")
ax.set_title("XGBoost Top 20 Feature Importance", fontweight="bold")
ax.grid(axis="x", alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig6_feature_importance.png"); plt.close()
print("Saved fig6")

# FIG 7 — MLP training curves
fig, ax = plt.subplots(figsize=(8, 4.5))
ep = range(1, len(h_mlp.history["loss"]) + 1)
ax.plot(ep, h_mlp.history["loss"],     color="#C00000", linewidth=2, label="Train Loss")
ax.plot(ep, h_mlp.history["val_loss"], color="#C00000", linewidth=2,
        linestyle="--", alpha=0.7, label="Val Loss")
ax.set_title("Deep MLP Training Curves", fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.legend(); ax.grid(alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig7_nn_training.png"); plt.close()
print("Saved fig7")

# FIG 8 — model ranking
fig, ax = plt.subplots(figsize=(10, 4))
pairs = sorted([(n, all_metrics[n]["F1"]) for n in MODEL_ORDER],
               key=lambda x: x[1], reverse=True)
ns, fs = zip(*pairs)
cs = [PALETTE[n] for n in ns]
bars = ax.barh(range(len(ns)), fs, color=cs, edgecolor="white", height=0.5)
ax.set_yticks(range(len(ns))); ax.set_yticklabels(ns, fontsize=12)
ax.invert_yaxis()
ax.set_xlabel("Weighted F1-Score", fontweight="bold")
ax.set_title("Model Ranking — UNSW-NB15", fontweight="bold")
for bar, val in zip(bars, fs):
    ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=11, fontweight="bold")
ax.set_xlim(min(fs)-0.03, max(fs)+0.03); ax.grid(axis="x", alpha=0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig8_model_ranking.png"); plt.close()
print("Saved fig8")

print(f"\n{'='*60}")
print(f"  DONE!  Total: {(time.time()-T0)/60:.1f} min")
best = max(all_metrics, key=lambda n: all_metrics[n]["F1"])
print(f"  Best model: {best} (F1={all_metrics[best]['F1']:.4f})")
print(f"  Figures: {os.path.abspath(OUT)}/")
print(f"{'='*60}")