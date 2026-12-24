from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from forecast import forecast_series, load

app = FastAPI(title="Demand Forecast API")
booster, history, meta = load()


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "trained_through": meta["trained_through"]}


@app.get("/forecast")
def forecast(store: int = Query(..., ge=1), item: int = Query(..., ge=1)):
    try:
        out = forecast_series(history, booster, store, item)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown store or item")
    return {
        "store": store,
        "item": item,
        "horizon_days": len(out),
        "model": meta["model"],
        "trained_through": meta["trained_through"],
        "backtest_wape": meta["backtest_wape"],
        "forecast": [{"date": d, "sales": round(max(float(v), 0.0), 1)}
                     for d, v in zip(out["date"], out["forecast"])],
    }
