"""Model ki sehat ki jaanch: naye actual sales ko model ki forecast se milao.

Normal chalao  : python src/monitor.py
Nakli jhatka   : python src/monitor.py --scale 0.6            (sab stores 40% gire)
Ek store par   : python src/monitor.py --scale 0.5 --store 3
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from features import FEATURES, H, load_features

WAPE_LIMIT = 1.3   # backtest WAPE ka 1.3 guna se zyada ho to alert
BIAS_LIMIT = 0.10  # total forecast 10% se zyada upar ya neeche ho to alert

ap = argparse.ArgumentParser()
ap.add_argument("--scale", type=float, default=1.0, help="actual sales ko isse guna karo (simulation)")
ap.add_argument("--store", type=int, default=None, help="scale sirf is store par lagao")
args = ap.parse_args()

# Model: fold0 wala, jo aakhri 28 din se pehle tak ke data par train hua tha.
# Final model in 28 din par train ho chuka hai, usse jaanchna beimaani hoti.
df = load_features()
test = df[df["date"] > df["date"].max() - pd.Timedelta(days=H)].copy()
test["sales"] = test["sales"].astype(float)
booster = lgb.Booster(model_file="models/lgbm_fold0.txt")
test["pred"] = booster.predict(test[FEATURES])

if args.scale != 1.0:
    mask = np.ones(len(test), bool) if args.store is None else (test["store"].astype(int) == args.store).to_numpy()
    test.loc[mask, "sales"] = test.loc[mask, "sales"] * args.scale

ref = json.loads((Path("artifacts") / "meta.json").read_text())["backtest_wape"]
wape = (test["sales"] - test["pred"]).abs().sum() / test["sales"].sum()
bias = test["pred"].sum() / test["sales"].sum() - 1   # + matlab model ne zyada bola

test["store"] = test["store"].astype(int)
per_store = (test.assign(err=(test["sales"] - test["pred"]).abs())
             .groupby("store").apply(lambda g: g["err"].sum() / g["sales"].sum(), include_groups=False))
bad_stores = per_store[per_store > WAPE_LIMIT * ref * 1.15].index.tolist()

alerts = []
if wape > WAPE_LIMIT * ref:
    alerts.append(f"WAPE {wape:.3f} backtest ({ref:.3f}) ke {WAPE_LIMIT} guna se zyada hai")
if abs(bias) > BIAS_LIMIT:
    alerts.append(f"Forecast bias {bias:+.1%}, limit +/-{BIAS_LIMIT:.0%}")
if bad_stores:
    alerts.append(f"In stores ki error bahut zyada hai: {bad_stores}")

report = {"window": [str(test["date"].min().date()), str(test["date"].max().date())],
          "wape": round(float(wape), 4), "backtest_wape": ref, "bias": round(float(bias), 4),
          "per_store_wape": {int(k): round(float(v), 3) for k, v in per_store.items()},
          "status": "ALERT" if alerts else "OK", "alerts": alerts}
Path("reports").mkdir(exist_ok=True)
Path("reports/monitor.json").write_text(json.dumps(report, indent=2))

print("Window:", report["window"][0], "to", report["window"][1])
print("WAPE %.3f (backtest %.3f) | bias %+.1f%%" % (wape, ref, bias * 100))
print("Per-store WAPE:", report["per_store_wape"])
print("STATUS:", report["status"])
for a in alerts:
    print("  -", a)
raise SystemExit(1 if alerts else 0)
