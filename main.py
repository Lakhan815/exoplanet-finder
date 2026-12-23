import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

RUN_PLOTS = True
RUN_RAW_CV = False
RUN_SINGLE_SPLIT = False 

df = pd.read_csv("exoTrain.csv")
y = (df["LABEL"] == 2).astype(int)
flux_df = df.drop(columns="LABEL")

print("Stars:", len(df), "| planets:", y.sum())
print("Random-guess PR-AUC:", round(y.mean(), 4))

def features(flux):
    return {
        "min": flux.min(),
        "typical": flux.mean(),
        "wiggle": flux.std(),
    }


if RUN_PLOTS:
    planet_flux = df[df["LABEL"] == 2].iloc[0].drop(labels="LABEL").astype(float)
    no_planet_flux = df[df["LABEL"] == 1].iloc[0].drop(labels="LABEL").astype(float)

    print("Planet-star features:", features(planet_flux))
    print("No-planet-star features:", features(no_planet_flux))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(planet_flux.iloc[:600].to_numpy(), linewidth=1)
    axes[0].set_title("Star labeled with a planet (LABEL=2)")
    axes[0].set_ylabel("Flux")
    axes[0].grid(alpha=0.25)

    axes[1].plot(no_planet_flux.iloc[:600].to_numpy(), linewidth=1, color="tab:orange")
    axes[1].set_title("Star labeled without a planet (LABEL=1)")
    axes[1].set_xlabel("Reading number (time)")
    axes[1].set_ylabel("Flux")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Kepler light-curve examples", fontsize=14)
    fig.tight_layout()
    plt.show()

feats3 = flux_df.agg(["min", "mean", "std"], axis=1)

feats4 = feats3.copy()
feats4["dip_z"] = (feats4["mean"] - feats4["min"]) / feats4["std"]

feats5 = feats3.copy()
q1 = flux_df.quantile(0.25, axis=1)
q3 = flux_df.quantile(0.75, axis=1)
feats5["dip_robust"] = (flux_df.median(axis=1) - feats3["min"]) / (q3 - q1)

print("Feature table shapes:", feats3.shape, feats4.shape, feats5.shape)

model = RandomForestClassifier(
    n_estimators=50, class_weight="balanced", random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = [
    ("3 features", feats3),
    ("+ dip_z", feats4),
    ("+ dip_robust", feats5),
]
if RUN_RAW_CV:
    candidates.insert(0, ("raw flux", flux_df))

for name, X in candidates:
    s = cross_val_score(model, X, y, cv=cv, scoring="average_precision")
    print(f"{name:13}", s.round(3), "mean", s.mean().round(3))

print("random guess:", round(y.mean(), 4))

print("\ndip_z by class (0 = no planet, 1 = planet):")
print(feats4.groupby(y)["dip_z"].describe())


if RUN_SINGLE_SPLIT:
    X_train, X_test, y_train, y_test = train_test_split(
        flux_df, y, stratify=y, random_state=42, test_size=0.2
    )
    model.fit(X_train, y_train)

    threshold = 0.05
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print("\nPlanet predictions:", y_pred.sum(), "| actual planets:", y_test.sum())
    print("Probabilities for actual planets:", y_prob[y_test == 1])
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))
    print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")