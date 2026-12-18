# Rent Estimator for German Cities

A web app that estimates the monthly base rent of a flat in Berlin, Munich, Hamburg, Cologne, Frankfurt, Stuttgart, Leipzig or Dresden.
Individual project for M516 Business Project in Big Data & AI, Gisma University of Applied Sciences.

**Student:** Birva Badheka, GH1048088
**Video demonstration:** ADD YOUR VIDEO LINK HERE

![The app](docs/images/app_estimate.png)

## What the app does
| Tab | Question it answers |
|---|---|
| Estimate the rent | What would this flat usually cost, and is an advert too expensive? |
| Districts for my budget | Where could I afford a flat like this? |
| Compare cities | What would the same flat cost in the other cities? |
| How good is the model? | How far can I trust the estimates? |

## Start the app
You need Python 3.11 or newer.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens at http://localhost:8501. If your scikit-learn version differs from the one that saved the model, the app trains the model again on its first start (about one minute).

## Project structure
```
app.py                  web app (Streamlit)
src/clean_data.py       step 1: clean the raw data
src/rent_model.py       step 2: compare, test and save the model; backend of the app
tests/test_project.py   automatic tests
data/                   cleaned adverts, cleaning log, test estimates
model/                  saved model and its test results
docs/images/            screenshots and flow diagram
```

## Repeat every step
1. Download `immo_data.csv` from [Kaggle](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany) and put it in `data/`. It is too large for GitHub.
2. `python src/clean_data.py`
3. `python src/rent_model.py`
4. `python -m pytest`

## Results
Tested on 9,101 adverts that the model had not seen:

| | Average error | Median error | Within 20% of the advert |
|---|---|---|---|
| Simple rule (size x median rent per sqm) | 226 EUR | 19.3% | 51.3% |
| **Gradient boosting** | **130 EUR** | **9.5%** | **80.6%** |

## Limits
- The adverts are from September 2018 to February 2020. Rents have changed since then.
- These are asking rents from one website, not signed contracts, and not an official rent index (Mietspiegel).

## Data and AI use
Data: corrieaar, *Apartment rental offers in Germany*, Kaggle. Code and documentation were drafted with the AI assistant Claude (Anthropic).
