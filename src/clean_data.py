"""Step 1: turn the raw Kaggle file into a small, clean file for eight German cities."""
import re
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
CITIES = {"Berlin": "Berlin", "München": "Munich", "Hamburg": "Hamburg", "Köln": "Cologne",
          "Frankfurt_am_Main": "Frankfurt", "Stuttgart": "Stuttgart", "Leipzig": "Leipzig", "Dresden": "Dresden"}
COLUMNS = {"regio2": "city", "regio3": "district", "livingSpace": "size", "noRooms": "rooms",
           "floor": "floor", "yearConstructed": "year_built", "condition": "condition",
           "typeOfFlat": "flat_type", "balcony": "balcony", "hasKitchen": "kitchen", "lift": "lift",
           "garden": "garden", "cellar": "cellar", "geo_plz": "postcode", "date": "snapshot", "baseRent": "rent"}


def clean(raw):
    """Return the cleaned listings and a log of how many rows each rule removed."""
    flats = raw[raw["regio2"].isin(CITIES)].rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    flats["city"] = flats["city"].map(CITIES)
    flats["district"] = [re.sub(r"^(.+) \1$", r"\1", re.sub(r"_+", " ", d)) for d in flats["district"]]  # "Mitte Mitte" -> "Mitte"
    log = [("Listings in the eight cities", len(flats))]

    def keep(rule, text):
        nonlocal flats
        flats = flats[rule]
        log.append((text, len(flats)))

    keep(flats["size"].between(10, 300) & flats["rooms"].between(1, 10), "Size 10-300 sqm and 1-10 rooms")
    keep(flats["rent"].between(100, 10_000), "Rent 100-10,000 EUR")
    keep((flats["rent"] / flats["size"]).between(3, 60), "Rent per sqm 3-60 EUR")
    advert = ["postcode", "district", "size", "rooms", "floor", "rent"]
    keep(~flats.duplicated(advert, keep="last"), "Repeated adverts removed")

    # Implausible values become "unknown" instead of deleting the whole flat
    flats["year_built"] = flats["year_built"].where(flats["year_built"].between(1800, 2022))
    flats["floor"] = flats["floor"].where(flats["floor"].between(-1, 45))
    for column in ["condition", "flat_type"]:
        flats[column] = flats[column].fillna("unknown").str.replace("_", " ")
    for column in ["balcony", "kitchen", "lift", "garden", "cellar"]:
        flats[column] = flats[column].astype(int)
    return flats.reset_index(drop=True), pd.DataFrame(log, columns=["step", "rows_left"])


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "immo_data.csv"
    flats, log = clean(pd.read_csv(source, usecols=list(COLUMNS)))
    flats.to_csv(DATA / "flats_clean.csv", index=False)
    log.to_csv(DATA / "cleaning_log.csv", index=False)
    print(log.to_string(index=False))
