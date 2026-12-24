import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from features import FEATURES, H, load_features
from forecast import forecast_series

df = load_features()
last = df["date"].max()

model = lgb.LGBMRegressor(
    objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=63,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
)
model.fit(df[FEATURES], df["sales"])

art = Path("artifacts")
art.mkdir(exist_ok=True)
model.booster_.save_model(str(art / "lgbm_final.txt"))

hist = df[df["date"] > last - pd.Timedelta(days=400)][["date", "store", "item", "sales"]].copy()
hist["store"] = hist["store"].astype(int)
hist["item"] = hist["item"].astype(int)
hist.to_csv(art / "history.csv.gz", index=False)

res = pd.read_csv("reports/lgbm_results.csv")
base = pd.read_csv("reports/baselines.csv")
base = base[base["model"] == "same_weekday_avg_4w"]
meta = {
    "model": "LightGBM (poisson), 13 features, 28-day horizon",
    "trained_through": str(last.date()),
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "training_rows": int(len(df)),
    "backtest_wape": round(float(res["lgbm_WAPE"].mean()), 4),
    "baseline_wape": round(float(base["WAPE"].mean()), 4),
}
(art / "meta.json").write_text(json.dumps(meta, indent=2))

# Training aur serving ke features mel khate hain ya nahi, iski jaanch:
# aakhri 28 din chhupao, bacha hua sirf 400 din ka data API wale raaste ko do
# (production jaisa), aur uski forecast ko poore data ke features se bani
# prediction se milao. Dono barabar hone chahiye.
booster = lgb.Booster(model_file=str(art / "lgbm_final.txt"))
cut = last - pd.Timedelta(days=H)
window = df[(df["date"] <= cut) & (df["date"] > cut - pd.Timedelta(days=400))][
    ["date", "store", "item", "sales"]].copy()
window["store"] = window["store"].astype(int)
window["item"] = window["item"].astype(int)
served = forecast_series(window, booster, 1, 1)
rows = df[(df["store"] == 1) & (df["item"] == 1) & (df["date"] > cut)]
offline = booster.predict(rows[FEATURES])
diff = float(np.abs(served["forecast"].to_numpy() - offline).max())
print("Saved model, history and meta in artifacts/")
print("Serving vs offline features, max difference: %.6f" % diff)
assert diff < 1e-6, "Training aur serving ke features alag hain!"
