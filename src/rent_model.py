"""Step 2: compare models, test the best one and save it. Also used by the app to make estimates."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
DATA, MODEL_FILE, RESULTS_FILE = ROOT / "data", ROOT / "model" / "rent_model.joblib", ROOT / "model" / "results.json"
NUMBERS = ["size", "rooms", "floor", "year_built", "balcony", "kitchen", "lift", "garden", "cellar"]
LABELS = ["city", "condition", "flat_type", "snapshot"]
INPUTS = NUMBERS + LABELS + ["place"]
FINAL = "Gradient boosting"


def load_flats():
    flats = pd.read_csv(DATA / "flats_clean.csv")
    flats["place"] = flats["city"] + " / " + flats["district"]   # some district names exist in two cities
    return flats


def same_flat(flats):
    """One number per flat, so that a re-advertised flat never sits in both training and test data."""
    return flats.groupby(["postcode", "district", "size", "rooms"]).ngroup()


class PricePerSqm:
    """Simple rule to beat: size x median rent per sqm of the city."""
    def fit(self, X, y):
        self.rate = (y / X["size"]).groupby(X["city"]).median()
        return self

    def predict(self, X):
        return (X["city"].map(self.rate) * X["size"]).to_numpy()


def build_models():
    def on_log_rent(features, model):     # log scale: a 10% error counts the same for cheap and expensive flats
        return TransformedTargetRegressor(make_pipeline(features, model), func=np.log, inverse_func=np.exp)

    def tree_features():
        return make_column_transformer(
            (TargetEncoder(target_type="continuous", random_state=0), ["place"]),
            (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), LABELS),
            ("passthrough", NUMBERS))

    linear_features = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        (make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["size"]),
        (OneHotEncoder(handle_unknown="ignore", min_frequency=10), LABELS + ["place"]))
    forest = make_pipeline(SimpleImputer(), RandomForestRegressor(200, min_samples_leaf=2, max_features=0.5,
                                                                 n_jobs=-1, random_state=0))
    boosting = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                             l2_regularization=1, random_state=0)
    return {"Linear regression": on_log_rent(linear_features, Ridge()),
            "Random forest": on_log_rent(tree_features(), forest),
            FINAL: on_log_rent(tree_features(), boosting)}


def score(actual, estimate):
    error = np.abs(estimate / actual - 1)
    return {"MAE_EUR": round(mean_absolute_error(actual, estimate), 1), "median_error_pct": round(100 * np.median(error), 1),
            "within_20_pct": round(100 * (error <= 0.20).mean(), 1), "R2": round(r2_score(actual, estimate), 3)}


def train():
    flats = load_flats()
    train_rows, test_rows = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(flats, groups=same_flat(flats)))
    old, new = flats.iloc[train_rows], flats.iloc[test_rows]
    results = {"rows": {"train": len(old), "test": len(new)}, "cross_validation": {}, "test": {}}

    # 1. Choose the model with 5-fold cross-validation on the training data only
    folds = list(GroupKFold(5).split(old, groups=same_flat(old)))
    rule = pd.Series(index=old.index, dtype=float)
    for a, b in folds:
        rule.iloc[b] = PricePerSqm().fit(old.iloc[a], old["rent"].iloc[a]).predict(old.iloc[b])
    results["cross_validation"]["Price-per-sqm rule"] = score(old["rent"], rule)
    for name, model in build_models().items():
        estimate = cross_val_predict(model, old[INPUTS], old["rent"], cv=folds)
        results["cross_validation"][name] = score(old["rent"], estimate)
        if name == FINAL:     # errors on unseen flats give an honest 80% range for each city
            ratio = old["rent"] / estimate
            ranges = ratio.groupby(old["city"]).quantile([0.1, 0.9]).unstack()

    # 2. Test the chosen model once on flats it has never seen
    model = build_models()[FINAL].fit(old[INPUTS], old["rent"])
    estimate = model.predict(new[INPUTS])
    results["test"]["Price-per-sqm rule"] = score(new["rent"], PricePerSqm().fit(old, old["rent"]).predict(new))
    results["test"][FINAL] = score(new["rent"], estimate)
    low, high = (estimate * new["city"].map(ranges[q]) for q in (0.1, 0.9))
    results["range_coverage_pct"] = round(100 * new["rent"].between(low, high).mean(), 1)
    results["by_city"] = {c: score(new["rent"][new["city"] == c], estimate[new["city"] == c]) for c in sorted(flats["city"].unique())}
    parts = permutation_importance(model, new[INPUTS], new["rent"], scoring="neg_mean_absolute_error", n_repeats=5, random_state=0)
    results["importance_EUR"] = dict(sorted(zip(INPUTS, parts.importances_mean.round(1).tolist()), key=lambda p: -p[1]))

    # 3. Save the tested model for the app
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "ranges": ranges, "sklearn": sklearn.__version__}, MODEL_FILE)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    pd.DataFrame({"actual": new["rent"], "estimate": estimate.round(), "city": new["city"]}).to_csv(DATA / "test_estimates.csv", index=False)
    return results


class RentEstimator:
    """Backend of the app: loads the saved model and answers questions about rents."""
    def __init__(self):
        if not MODEL_FILE.exists() or joblib.load(MODEL_FILE)["sklearn"] != sklearn.__version__:
            train()               # first start, or a different scikit-learn version
        saved = joblib.load(MODEL_FILE)
        self.model, self.ranges = saved["model"], saved["ranges"]
        self.results = json.loads(RESULTS_FILE.read_text())
        self.listings = load_flats().groupby(["city", "district"]).size().rename("listings").reset_index()

    def estimate(self, flat):
        """flat: dict with city, district and the flat's features. Returns (low, estimate, high) in EUR."""
        row = pd.DataFrame([{**flat, "place": f"{flat['city']} / {flat['district']}"}])
        rent = float(self.model.predict(row[INPUTS])[0])
        low, high = self.ranges.loc[flat["city"]]
        return rent * low, rent, rent * high

    def by_district(self, flat, city, min_listings=10):
        """Estimated rent of the same flat in every district of a city."""
        table = self.listings.query("city == @city and listings >= @min_listings").copy()
        rows = table.assign(place=table["city"] + " / " + table["district"], **{k: v for k, v in flat.items() if k not in ("city", "district")})
        table["rent"] = self.model.predict(rows[INPUTS])
        return table.sort_values("rent").reset_index(drop=True)

    def by_city(self, flat):
        """Average over districts, weighted by the number of listings."""
        average = {}
        for city in self.ranges.index:
            t = self.by_district(flat, city)
            average[city] = np.average(t["rent"], weights=t["listings"])
        return pd.Series(average, name="rent").sort_values(ascending=False)


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
