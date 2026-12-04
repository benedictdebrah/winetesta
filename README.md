# Wine Quality Prediction

An interactive web app for estimating wine quality from production sensor readings. A FastAPI backend serves the frontend and runs the fitted scikit-learn pipeline in `models/linear_regression_wine_quality.pkl`.

## Run locally

Use Python 3.11 or newer. From the project root, install the dependencies and start the API:

```bash
python -m pip install -e .
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The form has a **Load sample** action for trying a representative simulated input. The interactive API reference is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API

- `GET /api/health` — reports whether the model loaded at startup.
- `POST /api/predict` — accepts JSON sensor data and returns a `quality_score`.
- `POST /predict/` — compatibility alias for the original prediction endpoint.

Example request:

```json
{
  "wine_type": "red",
  "alcohol": 10.5,
  "citric_acid": 0.27,
  "density": 0.996,
  "ph": 3.2,
  "residual_sugar": 2.2,
  "total_sulfur_dioxide": 50,
  "fixed_acidity": 7.4
}
```

Wine type must be `red` or `white`. Numeric inputs are checked against broad physical bounds; invalid input receives a validation error. The model is loaded once when the application starts, and startup fails with an explicit error if the model file is missing or its feature names do not match the API.

## Tests

Run the API smoke tests with:

```bash
python -m unittest discover -s tests
```

## Model limitation

The business goal is a maximum deviation of 0.5 points from expert ratings. The application returns the trained model's point estimate; it does not calculate an uncertainty interval or guarantee that error threshold. Validate the model on a representative, held-out production dataset before using predictions for release or investment decisions.
