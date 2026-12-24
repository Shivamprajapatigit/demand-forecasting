from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from features import FEATURES, H, load_features

df = load_features()

baseline = pd.read_csv("reports/baselines.csv")
baseline = baseline[baseline["model"] == "same_weekday_avg_4w"].set_index("fold")["WAPE"]

Path("models").mkdir(exist_ok=True)
last_date = df["date"].max()
rows, preds = [], []
for k in range(5):
    test_end = last_date - pd.Timedelta(days=H * k)
    test_start = test_end - pd.Timedelta(days=H - 1)
    train = df[df["date"] < test_start]
    test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]

    model = lgb.LGBMRegressor(
        objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=63,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    model.fit(train[FEATURES], train["sales"])
    pred = model.predict(test[FEATURES])

    y = test["sales"].to_numpy()
    err = np.abs(y - pred)
    rows.append({"fold": k, "baseline_WAPE": baseline[k],
                 "lgbm_MAE": err.mean(), "lgbm_WAPE": err.sum() / y.sum()})

    out = test[["date", "store", "item", "sales"]].copy()
    out["pred"] = pred
    out["fold"] = k
    out["test_start"] = test_start
    preds.append(out)
    if k == 0:
        model.booster_.save_model("models/lgbm_fold0.txt")
    print("done fold", k)

pd.concat(preds).to_csv("reports/oof_predictions.csv", index=False)

res = pd.DataFrame(rows)
res["better_by_%"] = (1 - res["lgbm_WAPE"] / res["baseline_WAPE"]) * 100
res.to_csv("reports/lgbm_results.csv", index=False)
print(res.round(3).to_string(index=False))
print("\nAverage: baseline WAPE %.3f | LightGBM WAPE %.3f | LightGBM MAE %.2f"
      % (res["baseline_WAPE"].mean(), res["lgbm_WAPE"].mean(), res["lgbm_MAE"].mean()))
