import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt


def find_project_root(marker="raw_data_per_submap"):
    """Zoekt omhoog naar de project root die de marker-map bevat."""
    current = Path.cwd().resolve()
    for parent in [current] + list(current.parents):
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(
        f"Kon project root niet vinden. Geen map '{marker}' gevonden boven {current}"
    )


# ============================================================
# PADEN
# ============================================================
PROJECT_DIR = find_project_root("raw_data_per_submap")
MAP_DIR = PROJECT_DIR / "raw_data_per_submap" / "hoekhuis"
PARQUET_PATH = PROJECT_DIR / "locatie_data" / "huis788.parquet"

print("PROJECT_DIR:", PROJECT_DIR)
print("Wasmachine bestaat?", (MAP_DIR / "hoekhuis_wasmachine.csv").exists())
print("Parquet bestaat?  ", PARQUET_PATH.exists())


# ============================================================
# 1. DATA INLADEN
# ============================================================
# Wasmachine
wasmachine = pd.read_csv(MAP_DIR / "hoekhuis_wasmachine.csv")
wasmachine = wasmachine.rename(columns={"Unnamed: 0": "timestamp"})
wasmachine["timestamp"] = pd.to_datetime(wasmachine["timestamp"])
wasmachine = wasmachine[["timestamp", "POW"]].rename(columns={"POW": "wasmachine_pow"})

# Hoofdmeter (beter dan totaalverbruik omdat die niet negatief wordt)
totaal = pd.read_parquet(PARQUET_PATH)
totaal = totaal[totaal["ENAME"] == "hoofdmeter-16eda211b788"].copy()
totaal["timestamp"] = pd.to_datetime(totaal["timestamp"])
totaal = totaal[["timestamp", "POW"]].rename(columns={"POW": "totaal_pow"})

print("\nHoofdmeter sample:")
print(totaal.head())
print("Aantal rijen:", len(totaal))
print("Negatieve waarden:", (totaal["totaal_pow"] < 0).sum())
print(totaal["totaal_pow"].describe())


# ============================================================
# 2. ALIGNEN OP TIMESTAMP
# ============================================================
data = pd.merge(totaal, wasmachine, on="timestamp", how="inner")
data = data.sort_values("timestamp").reset_index(drop=True)

print(f"\nAantal rijen na alignen: {len(data):,}")
print(data.head())


# ============================================================
# 3. LABEL MAKEN (aan/uit)
# ============================================================
DREMPEL = 20  # Watt – pas eventueel aan (15, 25, 30…)

data["wasmachine_aan"] = (data["wasmachine_pow"].fillna(0) > DREMPEL).astype(int)

print("\nVerdeling aan/uit:")
print(data["wasmachine_aan"].value_counts(normalize=True).round(4))


# ============================================================
# 4. FEATURES UIT HOOFDMETER
# ============================================================
data["totaal_pow"] = data["totaal_pow"].astype(float)

# Rolling features (data is 5 seconden)
data["roll_mean_30s"]  = data["totaal_pow"].rolling(window=6,  min_periods=1).mean()   # 30s
data["roll_mean_1min"] = data["totaal_pow"].rolling(window=12, min_periods=1).mean()   # 1 min
data["roll_std_1min"]  = data["totaal_pow"].rolling(window=12, min_periods=1).std().fillna(0)
data["delta"]          = data["totaal_pow"].diff().fillna(0)
data["delta_abs"]      = data["delta"].abs()

feature_cols = [
    "totaal_pow",
    "roll_mean_30s",
    "roll_mean_1min",
    "roll_std_1min",
    "delta",
    "delta_abs"
]

X = data[feature_cols]
y = data["wasmachine_aan"]


# ============================================================
# 5. TRAIN / TEST SPLIT (op tijd, niet random)
# ============================================================
split_idx = int(len(data) * 0.70)

X_train = X.iloc[:split_idx]
X_test  = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test  = y.iloc[split_idx:]

print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"% aan in train: {y_train.mean():.3%}")
print(f"% aan in test : {y_test.mean():.3%}")


# ============================================================
# 6. MODEL
# ============================================================
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=14,
    min_samples_leaf=5,
    class_weight="balanced",   # belangrijk omdat "aan" minder vaak voorkomt
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# ============================================================
# 7. EVALUATIE
# ============================================================
y_pred = model.predict(X_test)

print("\n" + "="*55)
print("CLASSIFICATION REPORT")
print("="*55)
print(classification_report(y_test, y_pred, target_names=["uit", "aan"]))

print("\nConfusion Matrix (rijen = echt, kolommen = voorspeld):")
print(confusion_matrix(y_test, y_pred))

print(f"\nF1-score (klasse 'aan'): {f1_score(y_test, y_pred):.4f}")

print("\nFeature importance:")
for name, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {name:18s} → {imp:.3f}")


# ============================================================
# 8. PLOT (laatste ~1.5 dag van de testset)
# ============================================================
plot_df = data.iloc[split_idx:].copy()
plot_df["pred"] = y_pred

n_points = int(1.5 * 24 * 60 * 12)  # ~1.5 dag bij 5s interval
plot_df = plot_df.iloc[-n_points:]

fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

axes[0].plot(plot_df["timestamp"], plot_df["totaal_pow"], color="black", alpha=0.75, linewidth=0.8)
axes[0].set_ylabel("Watt")
axes[0].set_title("Hoofdmeter (totaalvermogen)")

axes[1].plot(plot_df["timestamp"], plot_df["wasmachine_pow"].fillna(0), color="steelblue", linewidth=0.9)
axes[1].set_ylabel("Watt")
axes[1].set_title("Echte wasmachine")

axes[2].plot(plot_df["timestamp"], plot_df["wasmachine_aan"], label="Echt", color="steelblue", alpha=0.8)
axes[2].plot(plot_df["timestamp"], plot_df["pred"], label="Voorspeld", color="crimson", alpha=0.75, linestyle="--")
axes[2].set_ylabel("Aan (1) / Uit (0)")
axes[2].set_title("Voorspelling vs Echt")
axes[2].legend()

plt.tight_layout()
plt.show()