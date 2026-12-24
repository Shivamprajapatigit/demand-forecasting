from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/raw/train.csv", parse_dates=["date"])

print("Shape:", df.shape)
print("Dates:", df["date"].min().date(), "to", df["date"].max().date())
print("Stores:", df["store"].nunique(), "| Items:", df["item"].nunique())
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated(["date", "store", "item"]).sum()))
print(df["sales"].describe().round(1))

out = Path("reports")
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
df.groupby("date")["sales"].sum().plot(ax=axes[0], title="Total daily sales")
df.groupby(df["date"].dt.dayofweek)["sales"].mean().plot.bar(ax=axes[1], title="Average sales by weekday (0=Mon)")
df.groupby(df["date"].dt.month)["sales"].mean().plot.bar(ax=axes[2], title="Average sales by month")
plt.tight_layout()
plt.savefig(out / "eda.png", dpi=120)
print("Saved reports/eda.png")
