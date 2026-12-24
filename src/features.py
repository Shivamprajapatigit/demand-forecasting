import numpy as np
import pandas as pd

H = 28
KEYS = ["store", "item"]
FEATURES = ["store", "item", "dow", "month", "day", "week",
            "lag_28", "lag_35", "lag_364", "roll7", "roll28", "ly_level", "growth"]


def make_features(df):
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
    return df


def load_features(path="data/raw/train.csv"):
    return make_features(pd.read_csv(path, parse_dates=["date"]))
