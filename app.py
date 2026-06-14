"""Flask web app for the Florida Panther Mortality Predictor.

Serves an interactive UI on top of ``panther_mortality_predictor.py``:

* enter a panther's attributes and get predicted cause-of-death probabilities
* view dataset overview statistics
* view the annual mortality trend and forecast

Run with::

    python app.py

then open http://127.0.0.1:5000 in a browser.
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from panther_mortality_predictor import (
    TARGET,
    annual_mortality_forecast,
    clean_data,
    find_dataset,
    load_data,
    predict_cause,
    season_for_month,
    train_and_evaluate,
)

try:
    import joblib
except Exception:  # pragma: no cover
    from sklearn.externals import joblib  # type: ignore

app = Flask(__name__)

MODEL_PATH = Path("panther_cause_model.joblib")

# Populated once at startup by ``bootstrap()``.
STATE: dict = {}


def bootstrap() -> None:
    """Load data, obtain a trained model, and precompute dashboard stats."""
    path = find_dataset()
    using_synthetic = path is None
    if using_synthetic:
        from panther_mortality_predictor import generate_synthetic_data

        raw = generate_synthetic_data()
    else:
        raw = load_data(path)

    df = clean_data(raw)

    # Train a fresh model (fast) so metrics/classes always match the data.
    model, metrics = train_and_evaluate(df, make_plots=False)
    joblib.dump(model, MODEL_PATH)

    # Historical yearly counts + forecast for the trend chart.
    yearly = (
        df.dropna(subset=["YEAR"])
        .groupby(df["YEAR"].astype(int))
        .size()
        .rename("deaths")
        .reset_index()
        .sort_values("YEAR")
    )
    forecast = annual_mortality_forecast(df, horizon=5, make_plots=False)

    cause_counts = df[TARGET].value_counts()

    STATE.update(
        {
            "df": df,
            "model": model,
            "accuracy": float(metrics.get("accuracy", float("nan"))),
            "n_records": int(len(df)),
            "n_classes": int(df[TARGET].nunique()),
            "year_min": int(df["YEAR"].min()),
            "year_max": int(df["YEAR"].max()),
            "top_cause": cause_counts.index[0],
            "top_cause_pct": float(cause_counts.iloc[0] / len(df) * 100),
            "cause_counts": cause_counts.to_dict(),
            "yearly": yearly,
            "forecast": forecast,
            "using_synthetic": using_synthetic,
            "data_source": "synthetic demo data" if using_synthetic else str(path),
        }
    )


@app.route("/")
def index():
    if not STATE:
        bootstrap()

    yearly = STATE["yearly"]
    forecast = STATE["forecast"]

    trend = {
        "history_years": [int(y) for y in yearly["YEAR"].tolist()],
        "history_deaths": [int(d) for d in yearly["deaths"].tolist()],
        "forecast_years": [int(y) for y in forecast["YEAR"].tolist()]
        if len(forecast)
        else [],
        "forecast_deaths": [float(d) for d in forecast["deaths"].tolist()]
        if len(forecast)
        else [],
    }

    causes = STATE["cause_counts"]
    cause_chart = {
        "labels": list(causes.keys()),
        "values": [int(v) for v in causes.values()],
    }

    context = {
        "accuracy": STATE["accuracy"],
        "n_records": STATE["n_records"],
        "n_classes": STATE["n_classes"],
        "year_min": STATE["year_min"],
        "year_max": STATE["year_max"],
        "top_cause": STATE["top_cause"],
        "top_cause_pct": STATE["top_cause_pct"],
        "using_synthetic": STATE["using_synthetic"],
        "data_source": STATE["data_source"],
        "default_year": STATE["year_max"],
        "trend": trend,
        "cause_chart": cause_chart,
    }
    return render_template("index.html", **context)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not STATE:
        bootstrap()

    data = request.get_json(silent=True) or request.form
    try:
        sex = str(data.get("sex", "Male"))
        age = float(data.get("age", 3.0))
        age_unit = str(data.get("age_unit", "Years")).lower()
        year = int(float(data.get("year", STATE["year_max"])))
        month = int(float(data.get("month", 6)))
        x = float(data.get("x", -9.07e6))
        y = float(data.get("y", 3.05e6))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    # Normalise age to years.
    if age_unit.startswith("day"):
        age_years = age / 365.25
    elif age_unit.startswith("month"):
        age_years = age / 12.0
    elif age_unit.startswith("week"):
        age_years = age / 52.0
    else:
        age_years = age

    result = predict_cause(
        STATE["model"], sex=sex, age_years=age_years, year=year, month=month, x=x, y=y
    )

    predictions = [
        {"cause": row["cause"], "probability": round(float(row["probability"]), 4)}
        for _, row in result.iterrows()
    ]
    return jsonify(
        {
            "predictions": predictions,
            "top": predictions[0] if predictions else None,
            "season": season_for_month(month),
            "age_years": round(age_years, 3),
        }
    )


if __name__ == "__main__":
    bootstrap()
    port = int(os.environ.get("PORT", 5001))
    print(f"\nData source: {STATE['data_source']}")
    print(f"Model accuracy: {STATE['accuracy']:.3f}")
    print(f"Serving on http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)
