import sys
from datetime import date, timedelta

sys.path.insert(0, "src")

from api import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_forecast_is_28_valid_days():
    r = client.get("/forecast", params={"store": 1, "item": 1})
    assert r.status_code == 200
    data = r.json()
    assert data["horizon_days"] == 28
    values = [f["sales"] for f in data["forecast"]]
    assert len(values) == 28 and all(v >= 0 for v in values)
    days = [date.fromisoformat(f["date"]) for f in data["forecast"]]
    assert all(b - a == timedelta(days=1) for a, b in zip(days, days[1:]))


def test_unknown_series_is_404():
    assert client.get("/forecast", params={"store": 99, "item": 1}).status_code == 404


def test_bad_input_is_422():
    assert client.get("/forecast", params={"store": 0, "item": 1}).status_code == 422
    assert client.get("/forecast", params={"item": 1}).status_code == 422
