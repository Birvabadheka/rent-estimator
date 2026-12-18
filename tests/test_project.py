"""Run with:  python -m pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from clean_data import COLUMNS, clean
from rent_model import RentEstimator

ADVERT = {"regio2": "München", "regio3": "Schwabing", "livingSpace": 60, "noRooms": 2, "floor": 1, "yearConstructed": 1990,
          "condition": "well_kept", "typeOfFlat": None, "balcony": True, "hasKitchen": True, "lift": False,
          "garden": False, "cellar": True, "geo_plz": 80801, "date": "Feb20", "baseRent": 1500}


@pytest.fixture(scope="module")
def estimator():
    return RentEstimator()


def test_cleaning_removes_wrong_and_repeated_adverts():
    wrong = [{"baseRent": 0}, {"livingSpace": 66100}, {"noRooms": 100}, {"regio2": "Bremen"}, {}]   # {} repeats the advert
    raw = pd.DataFrame([ADVERT] + [{**ADVERT, **w} for w in wrong])[list(COLUMNS)]
    flats, log = clean(raw)
    assert len(flats) == 1 and log["rows_left"].iloc[-1] == 1
    assert flats.loc[0, "city"] == "Munich" and flats.loc[0, "flat_type"] == "unknown"


FLAT = {"city": "Berlin", "district": "Neukölln", "size": 65, "rooms": 2, "floor": 2, "year_built": 1990,
        "condition": "well kept", "flat_type": "apartment", "snapshot": "Feb20", "balcony": 1, "kitchen": 1,
        "lift": 0, "garden": 0, "cellar": 0}


def test_estimate_is_sensible(estimator):
    low, rent, high = estimator.estimate(FLAT)
    assert 300 < low < rent < high < 3000
    assert estimator.estimate({**FLAT, "size": 120})[1] > rent
    assert estimator.estimate({**FLAT, "year_built": float("nan")})[1] > 0      # unknown year must work


def test_districts_and_cities(estimator):
    table = estimator.by_district(FLAT, "Berlin")
    assert table["rent"].is_monotonic_increasing and table["listings"].min() >= 10
    cities = estimator.by_city(FLAT)
    assert len(cities) == 8 and cities["Munich"] > cities["Leipzig"]


def test_model_beats_simple_rule(estimator):
    test = estimator.results["test"]
    assert test["Gradient boosting"]["MAE_EUR"] < 0.7 * test["Price-per-sqm rule"]["MAE_EUR"]


def test_app_starts_and_checks_an_advert():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not app.exception
    for city in app.sidebar.selectbox[0].options:          # every city must work
        assert not app.sidebar.selectbox[0].set_value(city).run().exception
    asked = next(n for n in app.number_input if n.label.startswith("Check an advert"))
    assert asked.set_value(19000).run().error[0].value.startswith("Higher than usual")
