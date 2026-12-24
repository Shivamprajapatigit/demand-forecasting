import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from features import FEATURES, load_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = pd.read_csv("reports/oof_predictions.csv", parse_dates=["date", "test_start"])
p["abs_err"] = (p["sales"] - p["pred"]).abs()
p["days_ahead"] = (p["date"] - p["test_start"]).dt.days + 1
p["week_ahead"] = ((p["days_ahead"] - 1) // 7 + 1).map(lambda w: f"week {w}")
p["dow"] = p["date"].dt.day_of_week


def table(by):
    t = p.groupby(by).agg(actual=("sales", "sum"), pred=("pred", "sum"), err=("abs_err", "sum"))
    t["WAPE"] = t["err"] / t["actual"]
    t["bias_%"] = (t["pred"] / t["actual"] - 1) * 100
    return t[["WAPE", "bias_%"]].round(3)


print("=== Window ke hisaab se (bias_% > 0 matlab zyada predict kiya) ===")
print(table("fold").to_string())
print("\n=== Weekday ke hisaab se (0 = Mon) ===")
print(table("dow").to_string())
print("\n=== Kitne din aage (horizon) ===")
print(table("week_ahead").to_string())
print("\n=== Store ke hisaab se ===")
print(table("store").to_string())
items = table("item").sort_values("WAPE")
print("\n=== Sabse achhe 5 item ===")
print(items.head(5).to_string())
print("\n=== Sabse kharab 5 item ===")
print(items.tail(5).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
for ax, k in zip(axes, [0, 4]):
    d = p[p["fold"] == k].groupby("date")[["sales", "pred"]].sum()
    ax.plot(d.index, d["sales"], label="actual")
    ax.plot(d.index, d["pred"], label="predicted")
    ax.set_title(f"Total daily sales, window {k}")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
plt.tight_layout()
plt.savefig("reports/forecast_vs_actual.png", dpi=120)

df = load_features()
start = p.loc[p["fold"] == 0, "test_start"].iloc[0]
recent = df[df["date"] >= start]
X = recent.sample(min(5000, len(recent)), random_state=0)[FEATURES]
booster = lgb.Booster(model_file="models/lgbm_fold0.txt")
contrib = booster.predict(X, pred_contrib=True)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values()
print("\n=== SHAP: har feature ka average asar (log-sales scale par) ===")
print(imp.sort_values(ascending=False).round(3).to_string())
plt.figure(figsize=(6, 4))
plt.barh(list(imp.index), imp.values)
plt.title("Mean |SHAP value| per feature")
plt.tight_layout()
plt.savefig("reports/shap_importance.png", dpi=120)
print("\nSaved reports/forecast_vs_actual.png and reports/shap_importance.png")
