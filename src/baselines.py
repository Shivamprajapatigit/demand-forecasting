import numpy as np
import pandas as pd

H = 28
KEYS = ["store", "item"]

df = pd.read_csv("data/raw/train.csv", parse_dates=["date"])
df["dow"] = df["date"].dt.day_of_week
last_date = df["date"].max()


def metrics(y, p):
    err = np.abs(y - p)
    return err.mean(), err.sum() / y.sum()


def average_by(train, days, by):
    end = train["date"].max()
    part = train[train["date"] > end - pd.Timedelta(days=days)]
    return part.groupby(by, as_index=False)["sales"].mean().rename(columns={"sales": "p"})


def predict(train, test):
    end = train["date"].max()
    last = train.loc[train["date"] == end, KEYS + ["sales"]].rename(columns={"sales": "p"})
    return {
        "naive_last_day": test.merge(last, on=KEYS, how="left")["p"].to_numpy(),
        "seasonal_naive_7d": test.merge(average_by(train, 7, KEYS + ["dow"]), on=KEYS + ["dow"], how="left")["p"].to_numpy(),
        "same_weekday_avg_4w": test.merge(average_by(train, 28, KEYS + ["dow"]), on=KEYS + ["dow"], how="left")["p"].to_numpy(),
        "flat_avg_4w": test.merge(average_by(train, 28, KEYS), on=KEYS, how="left")["p"].to_numpy(),
    }


rows = []
for k in range(5):
    test_end = last_date - pd.Timedelta(days=H * k)
    test_start = test_end - pd.Timedelta(days=H - 1)
    train = df[df["date"] < test_start]
    test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
    y = test["sales"].to_numpy()
    for name, p in predict(train, test).items():
        mae, wape = metrics(y, p)
        rows.append({"fold": k, "test_start": test_start.date(), "model": name, "MAE": mae, "WAPE": wape})

res = pd.DataFrame(rows)
res.to_csv("reports/baselines.csv", index=False)

print("Average over 5 test windows (best first):")
print(res.groupby("model")[["MAE", "WAPE"]].mean().sort_values("WAPE").round(3))
print("\nWAPE per window (0 = latest window):")
print(res.pivot(index="model", columns="fold", values="WAPE").round(3))
