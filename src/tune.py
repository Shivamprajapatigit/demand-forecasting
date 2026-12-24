import json

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from features import FEATURES, H, load_features

CONFIGS = {
    "A_default": dict(num_leaves=63, n_estimators=400, learning_rate=0.05),
    "B_regularized": dict(num_leaves=31, n_estimators=600, learning_rate=0.03,
                          min_child_samples=100, reg_lambda=5.0),
    "C_bigger": dict(num_leaves=127, n_estimators=300, learning_rate=0.05,
                     min_child_samples=50),
}
BASE = dict(objective="poisson", subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=42, verbose=-1)


def fit_eval(cfg, train, test):
    model = lgb.LGBMRegressor(**BASE, **cfg)
    model.fit(train[FEATURES], train["sales"])
    y = test["sales"].to_numpy()
    err = np.abs(y - model.predict(test[FEATURES]))
    return err.mean(), err.sum() / y.sum()


def window(df, end):
    start = end - pd.Timedelta(days=H - 1)
    return start, df[(df["date"] >= start) & (df["date"] <= end)]


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("demand-forecasting")

# 1) Pehle ke natije MLflow mein record karo, taaki teeno saath dikhein
base = pd.read_csv("reports/baselines.csv")
b = base[base["model"] == "same_weekday_avg_4w"]
with mlflow.start_run(run_name="baseline_same_weekday_avg_4w"):
    mlflow.set_tag("type", "baseline")
    mlflow.log_metric("WAPE", b["WAPE"].mean())
    mlflow.log_metric("MAE", b["MAE"].mean())
    for _, r in b.iterrows():
        mlflow.log_metric("fold_WAPE", r["WAPE"], step=int(r["fold"]))

default = pd.read_csv("reports/lgbm_results.csv")
with mlflow.start_run(run_name="lgbm_default"):
    mlflow.set_tag("type", "model")
    mlflow.log_params({**BASE, **CONFIGS["A_default"]})
    mlflow.log_metric("WAPE", default["lgbm_WAPE"].mean())
    mlflow.log_metric("MAE", default["lgbm_MAE"].mean())
    for _, r in default.iterrows():
        mlflow.log_metric("fold_WAPE", r["lgbm_WAPE"], step=int(r["fold"]))

# 2) Tuning: config validation window par chunte hain, test window par nahi
df = load_features()
last_date = df["date"].max()
rows = []
with mlflow.start_run(run_name="lgbm_tuned_nested"):
    mlflow.set_tag("type", "model")
    mlflow.log_param("configs", json.dumps(CONFIGS))
    for k in range(5):
        test_start, test = window(df, last_date - pd.Timedelta(days=H * k))
        val_start, val = window(df, test_start - pd.Timedelta(days=1))
        val_train = df[df["date"] < val_start]

        val_wape = {name: fit_eval(cfg, val_train, val)[1] for name, cfg in CONFIGS.items()}
        best = min(val_wape, key=val_wape.get)
        mae, wape = fit_eval(CONFIGS[best], df[df["date"] < test_start], test)

        mlflow.log_metric("fold_WAPE", wape, step=k)
        mlflow.log_param(f"chosen_fold{k}", best)
        rows.append({"fold": k, "chosen": best,
                     **{f"val_{n}": v for n, v in val_wape.items()},
                     "tuned_MAE": mae, "tuned_WAPE": wape})
        print("done fold", k, "chosen", best)

    res = pd.DataFrame(rows)
    res["default_WAPE"] = default["lgbm_WAPE"].to_numpy()
    res["change_%"] = (1 - res["tuned_WAPE"] / res["default_WAPE"]) * 100
    mlflow.log_metric("WAPE", res["tuned_WAPE"].mean())
    mlflow.log_metric("MAE", res["tuned_MAE"].mean())
    res.to_csv("reports/tuning_results.csv", index=False)
    mlflow.log_artifact("reports/tuning_results.csv")

print(res.round(3).to_string(index=False))
print("\nAverage WAPE: default %.4f | tuned %.4f | baseline %.4f"
      % (res["default_WAPE"].mean(), res["tuned_WAPE"].mean(), b["WAPE"].mean()))
