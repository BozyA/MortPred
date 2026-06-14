"""Florida Panther Mortality Predictor.

This module learns from the Florida Panther Mortality dataset (the same data
explored in ``Data Analysis.ipynb``) and builds two complementary models:

1. A *cause-of-death classifier* that predicts the most likely cause of
   mortality for a panther given its attributes (sex, age, location, year,
   month/season). The dominant real-world cause is vehicular trauma.
2. An *annual mortality-rate trend* model that fits the yearly number of
   recorded deaths and projects it forward, giving a simple "mortality rate"
   forecast.

The dataset schema (15 columns, 680 rows in the reference data) is::

    X, Y, OBJECTID, PANTHERID, SEX, AGE, LOCATION, CAUSE, YEAR, Date,
    last_edited_date, CauseLong, PANTHERID2, MORTID, AGE_UNITS

If the real CSV cannot be found, a clearly-labelled synthetic dataset that
mirrors this schema is generated so the full pipeline remains runnable for
demonstration. Point ``--data`` at the real file for genuine results.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

# scikit-learn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import joblib
except Exception:  # pragma: no cover - joblib ships with scikit-learn
    from sklearn.externals import joblib  # type: ignore


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Candidate locations for the real dataset (first existing one wins).
CANDIDATE_PATHS = [
    Path("Florida_Panther_Mortality.csv"),
    Path("data/Florida_Panther_Mortality.csv"),
    Path(
        r"C:/Users/User/Documents/My Writings/Lab Report Submission Preparation/"
        r"Dataset/Florida_Panther_Mortality.csv"
    ),
]

#: Features used by the cause-of-death classifier.
NUMERIC_FEATURES = ["AGE_YEARS", "X", "Y", "YEAR", "MONTH"]
CATEGORICAL_FEATURES = ["SEX", "SEASON"]
TARGET = "CAUSE"

#: Causes appearing fewer than this many times are folded into "Other" so the
#: classifier is not overwhelmed by tiny, unlearnable classes.
RARE_CAUSE_THRESHOLD = 8


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def find_dataset() -> Path | None:
    """Return the first existing candidate dataset path, or ``None``."""
    for path in CANDIDATE_PATHS:
        if path.exists():
            return path
    return None


def load_data(path: str | os.PathLike) -> pd.DataFrame:
    """Load the mortality CSV using the same encoding as the notebook."""
    df = pd.read_csv(path, encoding="latin1")
    return _normalise_columns(df)


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and any BOM from column names (e.g. ``﻿X``).

    A UTF-8 BOM read with ``latin1`` decodes to the three characters ``ï»¿``
    rather than the unicode ``\\ufeff`` character, so both forms are removed.
    """
    df = df.copy()
    cols = []
    for c in df.columns:
        name = str(c).replace("\ufeff", "").replace("\u00ef\u00bb\u00bf", "")
        cols.append(name.strip())
    df.columns = cols
    return df


def generate_synthetic_data(n: int = 680, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset mirroring the real schema.

    This is **only** used as a fallback for demonstration when the real CSV is
    unavailable. The cause probabilities are biased to roughly resemble the
    real distribution (vehicular trauma dominant) so the model has signal to
    learn, but the values are random and must not be treated as real data.
    """
    rng = np.random.default_rng(seed)

    causes = [
        "Vehicular trauma",
        "Intraspecific aggression",
        "Predation",
        "Disease",
        "Unknown",
        "Other natural",
    ]
    # Vehicular trauma is by far the most common real-world cause.
    base_p = np.array([0.58, 0.12, 0.06, 0.05, 0.10, 0.09])

    sex = rng.choice(["Male", "Female"], size=n, p=[0.6, 0.4])
    age_years = np.clip(rng.gamma(shape=2.0, scale=2.2, size=n), 0.02, 18).round(2)
    years = rng.integers(2000, 2025, size=n)
    months = rng.integers(1, 13, size=n)

    # Florida panther range in Web Mercator (metres).
    x = rng.normal(-9.07e6, 2.0e4, size=n)
    y = rng.normal(3.05e6, 2.5e4, size=n)

    # Make cause depend on features so the classifier can learn structure:
    # males and adults near roads are more likely vehicular; very young
    # animals more likely predation/disease.
    rows = []
    for i in range(n):
        p = base_p.copy()
        if sex[i] == "Male":
            p[0] += 0.08          # more roaming -> more vehicle deaths
            p[1] += 0.05          # intraspecific aggression
        if age_years[i] < 0.5:
            p[2] += 0.18          # predation of kittens
            p[3] += 0.08          # disease
            p[0] -= 0.20
        if months[i] in (1, 2, 12):
            p[0] += 0.05          # dispersal season road risk
        p = np.clip(p, 0.01, None)
        p = p / p.sum()
        rows.append(rng.choice(len(causes), p=p))

    cause = np.array(causes)[rows]
    dates = pd.to_datetime(
        dict(year=years, month=months, day=rng.integers(1, 28, size=n))
    )

    df = pd.DataFrame(
        {
            "X": x,
            "Y": y,
            "OBJECTID": np.arange(1, n + 1),
            "PANTHERID": [f"FP{i:04d}" for i in range(n)],
            "SEX": sex,
            "AGE": age_years,
            "LOCATION": "synthetic location",
            "CAUSE": cause,
            "YEAR": years,
            "Date": dates.dt.strftime("%Y/%m/%d 04:00:00+00"),
            "last_edited_date": "2025/01/01 00:00:00+00",
            "CauseLong": cause,
            "PANTHERID2": np.nan,
            "MORTID": np.nan,
            "AGE_UNITS": "Years",
        }
    )
    return df


# ---------------------------------------------------------------------------
# Cleaning / feature engineering
# ---------------------------------------------------------------------------

def _age_to_years(row: pd.Series) -> float:
    """Convert an AGE value to years using the AGE_UNITS column."""
    raw = row.get("AGE")
    units = str(row.get("AGE_UNITS", "Years")).strip().lower()
    value = pd.to_numeric(raw, errors="coerce")
    if pd.isna(value):
        return np.nan
    if units.startswith("day"):
        return float(value) / 365.25
    if units.startswith("month"):
        return float(value) / 12.0
    if units.startswith("week"):
        return float(value) / 52.0
    return float(value)  # already years (default)


_SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}


def season_for_month(month: int) -> str:
    """Return the meteorological season for a month number (1-12)."""
    try:
        return _SEASON_BY_MONTH.get(int(month), "Unknown")
    except (TypeError, ValueError):
        return "Unknown"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and engineer features required by the models."""
    df = _normalise_columns(df)

    # Age normalised to years.
    df["AGE_YEARS"] = df.apply(_age_to_years, axis=1)

    # Date parsing -> month / season.
    parsed = pd.to_datetime(df.get("Date"), errors="coerce", utc=True)
    df["MONTH"] = parsed.dt.month
    # Fall back to YEAR when month is missing so the column is usable.
    df["MONTH"] = df["MONTH"].fillna(df["MONTH"].median())
    df["SEASON"] = df["MONTH"].map(_SEASON_BY_MONTH).fillna("Unknown")

    # Normalise sex labels.
    df["SEX"] = (
        df.get("SEX", pd.Series(index=df.index, dtype=object))
        .astype(str)
        .str.strip()
        .str.capitalize()
        .replace({"Nan": "Unknown", "": "Unknown"})
    )

    # Numeric coordinates / year.
    for col in ("X", "Y", "YEAR"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no target.
    df = df[df[TARGET].notna() & (df[TARGET].astype(str).str.strip() != "")]

    # Group rare causes into "Other" so classes are learnable.
    counts = df[TARGET].value_counts()
    rare = counts[counts < RARE_CAUSE_THRESHOLD].index
    df[TARGET] = df[TARGET].where(~df[TARGET].isin(rare), other="Other")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cause-of-death classifier
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """Build the preprocessing + RandomForest classification pipeline."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", model)])


def train_and_evaluate(
    df: pd.DataFrame, make_plots: bool = True
) -> tuple[Pipeline, dict]:
    """Train the cause classifier and report performance."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[features]
    y = df[TARGET]

    # Stratify only when every class has at least 2 samples.
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    accuracy = pipe.score(X_test, y_test)

    print("\n=== Cause-of-death classifier ===")
    print(f"Test accuracy: {accuracy:.3f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    importances = _feature_importances(pipe)
    if importances is not None:
        print("Top feature importances:")
        for name, value in importances.head(10).items():
            print(f"  {name:<20} {value:.3f}")

    if make_plots:
        _plot_confusion(y_test, y_pred, labels=sorted(y.unique()))
        if importances is not None:
            _plot_importances(importances)

    metrics = {"accuracy": accuracy, "report": report}
    return pipe, metrics


def _feature_importances(pipe: Pipeline) -> pd.Series | None:
    """Return feature importances mapped back to readable names."""
    model = pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None
    prep = pipe.named_steps["prep"]
    try:
        names = prep.get_feature_names_out()
    except Exception:
        return None
    names = [n.split("__", 1)[-1] for n in names]
    series = pd.Series(model.feature_importances_, index=names)
    return series.sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Annual mortality-rate trend
# ---------------------------------------------------------------------------

def annual_mortality_forecast(
    df: pd.DataFrame, horizon: int = 5, make_plots: bool = True
) -> pd.DataFrame:
    """Fit yearly death counts and project ``horizon`` years forward."""
    yearly = (
        df.dropna(subset=["YEAR"])
        .groupby(df["YEAR"].astype(int))
        .size()
        .rename("deaths")
        .reset_index()
        .sort_values("YEAR")
    )
    if len(yearly) < 3:
        print("\nNot enough years to build a mortality-rate trend.")
        return yearly

    reg = LinearRegression()
    reg.fit(yearly[["YEAR"]], yearly["deaths"])

    last_year = int(yearly["YEAR"].max())
    future_years = np.arange(last_year + 1, last_year + 1 + horizon)
    future_pred = reg.predict(
        pd.DataFrame({"YEAR": future_years})
    ).clip(min=0)

    forecast = pd.DataFrame({"YEAR": future_years, "deaths": np.round(future_pred, 1)})

    print("\n=== Annual mortality-rate trend ===")
    print(f"Trend: {reg.coef_[0]:+.2f} deaths/year")
    print("Forecast:")
    for _, r in forecast.iterrows():
        print(f"  {int(r.YEAR)}: ~{r.deaths:.0f} deaths")

    if make_plots:
        _plot_trend(yearly, forecast, reg)

    return forecast


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------

def predict_cause(
    pipe: Pipeline,
    sex: str,
    age_years: float,
    year: int,
    month: int = 6,
    x: float = -9.07e6,
    y: float = 3.05e6,
) -> pd.DataFrame:
    """Predict cause-of-death probabilities for a single panther."""
    row = pd.DataFrame(
        [
            {
                "AGE_YEARS": age_years,
                "X": x,
                "Y": y,
                "YEAR": year,
                "MONTH": month,
                "SEX": str(sex).capitalize(),
                "SEASON": season_for_month(month),
            }
        ]
    )
    proba = pipe.predict_proba(row)[0]
    result = (
        pd.DataFrame({"cause": pipe.classes_, "probability": proba})
        .sort_values("probability", ascending=False)
        .reset_index(drop=True)
    )
    return result


# ---------------------------------------------------------------------------
# Plotting (imported lazily so the module works in headless environments)
# ---------------------------------------------------------------------------

def _plot_confusion(y_true, y_pred, labels) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="viridis",
        xticklabels=labels, yticklabels=labels,
    )
    plt.title("Cause-of-death confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.show()


def _plot_importances(importances: pd.Series) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    top = importances.head(10)[::-1]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=top.values, y=top.index, hue=top.index,
                palette="magma", legend=False)
    plt.title("Feature importances (cause classifier)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importances.png", dpi=200)
    plt.show()


def _plot_trend(yearly: pd.DataFrame, forecast: pd.DataFrame, reg) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.bar(yearly["YEAR"], yearly["deaths"], color="#4c72b0", label="Recorded")
    all_years = np.concatenate([yearly["YEAR"].values, forecast["YEAR"].values])
    plt.plot(
        all_years, reg.predict(pd.DataFrame({"YEAR": all_years})),
        color="crimson", lw=2, label="Trend",
    )
    plt.bar(
        forecast["YEAR"], forecast["deaths"],
        color="#dd8452", alpha=0.8, label="Forecast",
    )
    plt.title("Florida panther annual mortality with forecast")
    plt.xlabel("Year")
    plt.ylabel("Number of deaths")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mortality_forecast.png", dpi=200)
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Florida Panther Mortality Predictor")
    parser.add_argument("--data", help="Path to Florida_Panther_Mortality.csv")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Force use of the synthetic demo dataset",
    )
    parser.add_argument(
        "--model-out", default="panther_cause_model.joblib",
        help="Where to save the trained classifier",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Disable plot generation",
    )
    parser.add_argument(
        "--horizon", type=int, default=5, help="Years to forecast",
    )
    args = parser.parse_args()

    make_plots = not args.no_plots

    # Resolve the data source.
    if args.synthetic:
        print("Using synthetic demo data (--synthetic).")
        raw = generate_synthetic_data()
    else:
        path = Path(args.data) if args.data else find_dataset()
        if path and path.exists():
            print(f"Loading dataset: {path}")
            raw = load_data(path)
        else:
            print(
                "WARNING: real dataset not found. Falling back to SYNTHETIC demo "
                "data.\n         Pass --data <path-to-csv> for real results."
            )
            raw = generate_synthetic_data()

    df = clean_data(raw)
    print(f"\nRows after cleaning: {len(df)}")
    print(f"Cause classes: {sorted(df[TARGET].unique())}")

    pipe, _ = train_and_evaluate(df, make_plots=make_plots)
    annual_mortality_forecast(df, horizon=args.horizon, make_plots=make_plots)

    joblib.dump(pipe, args.model_out)
    print(f"\nSaved trained classifier to: {args.model_out}")

    # Example prediction.
    example = predict_cause(pipe, sex="Male", age_years=3.0, year=2025, month=1)
    print("\nExample prediction (Male, 3 yrs, Jan 2025):")
    print(example.to_string(index=False))


if __name__ == "__main__":
    main()
