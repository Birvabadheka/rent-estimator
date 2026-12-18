"""Step 3: the web app. Start it with:  streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rent_model import DATA, RentEstimator

st.set_page_config(page_title="Rent Estimator", page_icon="🏠", layout="wide")
CONDITIONS = ["unknown", "well kept", "refurbished", "modernized", "fully renovated", "mint condition",
              "first time use", "first time use after refurbishment", "need of renovation"]
FLAT_TYPES = ["apartment", "ground floor", "raised ground floor", "roof storey", "maisonette", "penthouse",
              "terraced flat", "loft", "half basement", "unknown"]


@st.cache_resource(show_spinner="Preparing the model. The first start can take a minute...")
def load_estimator():
    return RentEstimator()


estimator = load_estimator()
euro = "{:,.0f} €".format

st.title("🏠 Rent Estimator for German Cities")
st.caption("Monthly base rent without heating. Based on adverts from 2018 to 2020, so today's rents will usually be higher.")

with st.sidebar:
    st.header("Describe the flat")
    city = st.selectbox("City", list(estimator.ranges.index))
    districts = estimator.listings.query("city == @city and listings >= 10")["district"].tolist()
    district = st.selectbox("District", districts)
    size = st.slider("Size (sqm)", 15, 200, 65)
    rooms = st.slider("Rooms", 1.0, 8.0, 2.0, 0.5)
    floor = st.number_input("Floor (0 = ground floor)", -1, 40, 2)
    knows_year = st.checkbox("I know the year of construction", True)
    year = st.number_input("Year built", 1800, 2022, 1990, disabled=not knows_year)
    condition = st.selectbox("Condition", CONDITIONS, index=1)
    flat_type = st.selectbox("Type of flat", FLAT_TYPES)
    extras = {name: int(st.checkbox(label, name in ("kitchen", "balcony"))) for name, label in
              [("kitchen", "Fitted kitchen"), ("balcony", "Balcony"), ("lift", "Lift"), ("garden", "Garden"), ("cellar", "Cellar")]}

flat = {"city": city, "district": district, "size": size, "rooms": rooms, "floor": floor,
        "year_built": year if knows_year else float("nan"), "condition": condition, "flat_type": flat_type,
        "snapshot": "Feb20", **extras}          # Feb20 = newest adverts in the data
low, rent, high = estimator.estimate(flat)
estimate_tab, budget_tab, city_tab, quality_tab = st.tabs(
    ["Estimate the rent", "Districts for my budget", "Compare cities", "How good is the model?"])

with estimate_tab:
    a, b, c = st.columns(3)
    a.metric("Estimated rent", euro(rent))
    b.metric("Usual range", f"{euro(low)} - {euro(high)}")
    c.metric("Per sqm", f"{rent / size:.2f} €")
    st.caption("About 8 out of 10 similar flats are advertised within the usual range.")
    asked = st.number_input("Check an advert: what rent is being asked? (€)", 0, 20000, 0, 10)
    if asked:
        difference = f"{abs(asked / rent - 1):.0%} {'above' if asked > rent else 'below'} the estimate"
        if asked > high:
            st.error(f"Higher than usual: {difference}. Ask what justifies the price.")
        elif asked < low:
            st.warning(f"Lower than usual: {difference}. Check the flat's condition and whether the advert is genuine.")
        else:
            st.success(f"Within the usual range: {difference}.")

with budget_tab:
    budget = st.slider("Highest rent I can pay (€)", 200, 4000, int(round(rent, -1)), 10)
    table = estimator.by_district(flat, city)
    fits = table[table["rent"] <= budget]
    st.subheader(f"{len(fits)} of {len(table)} districts in {city} fit this budget")
    st.dataframe(fits[["district", "rent", "listings"]].rename(columns={"district": "District",
                 "rent": "Estimated rent (€)", "listings": "Adverts in the data"}).style.format({"Estimated rent (€)": "{:,.0f}"}),
                 hide_index=True, width="stretch")

with city_tab:
    st.subheader("The same flat in all eight cities")
    cities = estimator.by_city(flat)
    st.bar_chart(cities.round(), horizontal=True, sort=False, x_label="", y_label="Estimated rent (€)")
    st.caption("Average over each city's districts, weighted by the number of adverts.")

with quality_tab:
    results = estimator.results
    test = results["test"]["Gradient boosting"]
    a, b, c = st.columns(3)
    a.metric("Average error", euro(test["MAE_EUR"]))
    b.metric("Typical (median) error", f"{test['median_error_pct']} %")
    c.metric("Estimates within 20% of the advert", f"{test['within_20_pct']} %")
    st.write(f"Measured on {results['rows']['test']:,} adverts that the model did not see during training.")
    left, right = st.columns(2)
    left.subheader("Error by city")
    left.dataframe(pd.DataFrame(results["by_city"]).T[["MAE_EUR", "median_error_pct"]].rename(
        columns={"MAE_EUR": "Average error (€)", "median_error_pct": "Median error (%)"}).style.format("{:.1f}"))
    right.subheader("Advertised and estimated rent")
    right.scatter_chart(pd.read_csv(DATA / "test_estimates.csv").sample(1500, random_state=1), x="actual", y="estimate",
                        x_label="Advertised rent (€)", y_label="Estimated rent (€)", size=12)
