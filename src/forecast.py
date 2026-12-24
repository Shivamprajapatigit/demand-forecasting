import json
import os
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from features import FEATURES, H, make_features

MIN_HISTORY = 378  # ly_level ko lagbhag ek saal se zyada purana data chahiye
ART = Path(os.getenv("ARTIFACT_DIR", Path(__file__).resolve().parent.parent / "artifacts"))


@lru_cache(maxsize=1)
def load():
    booster = lgb.Booster(model_file=str(ART / "lgbm_final.txt"))
    history = pd.read_csv(ART / "history.csv.gz", parse_dates=["date"])
    meta = json.loads((ART / "meta.json").read_text())
    return booster, history, meta


def forecast_series(history, booster, store, item):
    """Agle 28 din ki forecast, history ke aakhri din ke baad se."""
    h = history[(history["store"] == store) & (history["item"] == item)]
    if h.empty:
        raise KeyError((store, item))
    if len(h) < MIN_HISTORY:
        raise ValueError(f"History too short: {len(h)} days, need {MIN_HISTORY}")
    last = h["date"].max()
    future = pd.DataFrame({
        "date": pd.date_range(last + pd.Timedelta(days=1), periods=H),
        "store": store, "item": item, "sales": float("nan"),
    })
    frame = make_features(pd.concat([h[["date", "store", "item", "sales"]], future]))
    rows = frame[frame["date"] > last]
    return pd.DataFrame({"date": rows["date"].dt.strftime("%Y-%m-%d"),
                         "forecast": booster.predict(rows[FEATURES])})
