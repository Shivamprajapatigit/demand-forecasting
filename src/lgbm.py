import lightgbm as lgb
import numpy as np
import pandas as pd

H = 28
KEYS = ["store", "item"]

df = pd.read_csv("data/raw/train.csv", parse_dates=["date"])
df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)

# Har feature sirf >= 28 din purane data se banta hai, isliye 28 din aage ki
# prediction ke waqt wo sab maujood hota hai (leakage nahi).
g = df.groupby(KEYS)["sales"]
df["lag_28"] = g.shift(28)
df["lag_35"] = g.shift(35)
df["lag_364"] = g.shift(364)
df["roll7"] = g.transform(lambda x: x.shift(28).rolling(7).mean())
df["roll28"] = g.transform(lambda x: x.shift(28).rolling(28).mean())
df["ly_level"] = g.transform(lambda x: x.shift(350).rolling(28).mean())
df["growth"] = (df["roll28"] / df["ly_level"]).replace([np.inf, -np.inf], np.nan)
df["dow"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["week"] = df["date"].dt.isocalendar().week.astype(int)
df["store"] = df["store"].astype("category")
df["item"] = df["item"].astype("category")

FEATURES = ["store", "item", "dow", "month", "day", "week",
            "lag_28", "lag_35", "lag_364", "roll7", "roll28", "ly_level", "growth"]

baseline = pd.read_csv("reports/baselines.csv")
baseline = baseline[baseline["model"] == "same_weekday_avg_4w"].set_index("fold")["WAPE"]

last_date = df["date"].max()
rows = []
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
    print("done fold", k)

res = pd.DataFrame(rows)
res["better_by_%"] = (1 - res["lgbm_WAPE"] / res["baseline_WAPE"]) * 100
res.to_csv("reports/lgbm_results.csv", index=False)
print(res.round(3).to_string(index=False))
print("\nAverage: baseline WAPE %.3f | LightGBM WAPE %.3f | LightGBM MAE %.2f"
      % (res["baseline_WAPE"].mean(), res["lgbm_WAPE"].mean(), res["lgbm_MAE"].mean()))

imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
print("\nTop features (last window model):")
print((imp / imp.sum()).sort_values(ascending=False).round(3).head(8).to_string())
