# Florida Panther Mortality Predictor

Builds on the exploratory analysis in `Data Analysis.ipynb` to turn the
Florida Panther Mortality dataset into two predictive models.

## What it does

`panther_mortality_predictor.py` provides:

1. **Cause-of-death classifier** – a `RandomForestClassifier` (inside a
   scikit-learn preprocessing pipeline) that predicts the most likely cause of
   mortality (e.g. *Vehicular trauma*, *Predation*, *Disease*) from a panther's
   attributes: sex, age, location (X/Y), year, and month/season.
2. **Annual mortality-rate trend** – aggregates recorded deaths per year, fits
   a linear trend, and forecasts the next few years.

It reports test accuracy, a classification report, a confusion matrix, feature
importances, and saves the trained model to `panther_cause_model.joblib`.

## Dataset

> **Note:** the dataset is **not bundled** with this repository. Place your own
> `Florida_Panther_Mortality.csv` in the project root (or pass `--data`). Without
> it, the tools fall back to a clearly-labelled synthetic demo dataset.

Expected file: `Florida_Panther_Mortality.csv` (latin-1 encoded), with columns:

```
X, Y, OBJECTID, PANTHERID, SEX, AGE, LOCATION, CAUSE, YEAR, Date,
last_edited_date, CauseLong, PANTHERID2, MORTID, AGE_UNITS
```

`AGE` is normalised to years using `AGE_UNITS` (Years/Months/Weeks/Days).

> If the CSV is not found, the script falls back to a clearly-labelled
> **synthetic** dataset so the pipeline runs end-to-end for demonstration.
> Always pass `--data` to the real CSV for genuine results.

## Usage

```bash
pip install -r requirements.txt

# Real data (auto-detects common locations, or pass the path explicitly)
python panther_mortality_predictor.py --data path/to/Florida_Panther_Mortality.csv

# Demonstration with synthetic data
python panther_mortality_predictor.py --synthetic

# Options
python panther_mortality_predictor.py --no-plots --horizon 10 --model-out my_model.joblib
```

On Windows with Anaconda, use that interpreter, e.g.:

```bash
C:\mdir\anaconda\python.exe panther_mortality_predictor.py --data <csv>
```

## Web app

A Flask web app (`app.py`) provides an interactive dashboard: enter a panther's
attributes to get cause-of-death probabilities, and view the mortality trend
and cause distribution.

```bash
pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:5001
```

On Windows with Anaconda:

```bash
C:\mdir\anaconda\python.exe app.py
```

The port defaults to `5001` and can be overridden with the `PORT` environment
variable. The model is retrained from the dataset on startup, so the metrics
shown always match the data.

## Programmatic use

```python
import joblib
from panther_mortality_predictor import load_data, clean_data, train_and_evaluate, predict_cause

df = clean_data(load_data("Florida_Panther_Mortality.csv"))
model, metrics = train_and_evaluate(df, make_plots=False)

predict_cause(model, sex="Male", age_years=3.0, year=2025, month=1)
```

## Outputs

These are generated at run time and are git-ignored:

- `panther_cause_model.joblib` – trained classifier
- `confusion_matrix.png`, `feature_importances.png`, `mortality_forecast.png`

## Project structure

```
.
├── app.py                          # Flask web app
├── panther_mortality_predictor.py  # Data pipeline, models, CLI
├── templates/index.html            # Web UI
├── Data Analysis.ipynb             # Exploratory data analysis
├── Florida_Panther_Mortality.csv   # Dataset (not committed; provide your own)
├── requirements.txt
├── LICENSE
└── README.md
```

## License

Released under the [MIT License](LICENSE).
