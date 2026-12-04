# Wine Quality Prediction

An interactive machine-learning app for estimating wine quality from production sensor readings. The project includes the analysis notebook, a fitted scikit-learn model, a FastAPI service, and a responsive web interface.

## Business problem

The project brief describes a producer making more than 200,000 bottles of red and white wine annually. The goal is to use production measurements to help identify quality issues before release. In the brief, the target score is the average of five expert ratings on a 1–10 scale.

The stated success criterion is that predictions should be no more than **0.5 points** from the true expert score. This is a target to evaluate—not a guarantee for every bottle.

## Project contents

- [`lr_wine.ipynb`](./lr_wine.ipynb) — exploration, training, evaluation, and model export.
- [`models/linear_regression_wine_quality.pkl`](./models/linear_regression_wine_quality.pkl) — fitted preprocessing and regression pipeline used by the app.
- [`app/`](./app) — FastAPI backend and static frontend.
- [`tests/test_app.py`](./tests/test_app.py) — focused model, validation, and route tests.
- [`Dockerfile`](./Dockerfile) — container setup for running the web app.

## Notebook and model

The notebook reports **1,658 observations** and predicts `quality_score` from eight inputs: wine type and seven numeric measurements. The original CSV is not included in this repository.

The notebook workflow:

1. Loads and explores the wine measurements and quality scores.
2. Fits an OLS regression for exploratory analysis.
3. Splits the observations 80/20 for training and testing with `random_state=42`.
4. Trains a scikit-learn linear-regression pipeline. Numeric inputs are transformed with Yeo-Johnson, capped using IQR-based winsorization, standardized, and filtered for correlated features. Wine type is one-hot encoded.
5. Measures MAE, RMSE, R², and the share of test predictions within ±0.5 points.
6. Logs model results to MLflow and exports the fitted pipeline to `models/linear_regression_wine_quality.pkl`.

### Results recorded in the notebook

| Metric | Held-out test result |
| --- | ---: |
| Mean absolute error (MAE) | 0.0987 |
| Root mean squared error (RMSE) | 0.1273 |
| R² | 0.9894 |
| Predictions within ±0.5 points | 99.70% |
| Predictions outside ±0.5 points | 1 |

These are saved notebook results, not metrics recalculated by the web app. The notebook's cross-validation cell uses the test partition, so treat it as a supplementary diagnostic—not an independent validation estimate.

### Run the notebook

Use Python 3.11 or newer. Install the project and notebook tools:

```bash
python -m pip install -e .
python -m pip install notebook matplotlib seaborn statsmodels mlflow
jupyter notebook lr_wine.ipynb
```

The notebook's data-loading cell currently points to a machine-specific absolute path. Update `pd.read_csv(...)` to the path of your own `wine_quality.csv` before running it; the dataset is not bundled here. Its first cell runs `uv pip install feature-engine`. If you do not use `uv`, install `feature-engine` with pip (already included in this project's dependencies) and skip that notebook cell.

After retraining, rerun the model-export cell to update the artifact consumed by the app.

## Run the web app locally

From the project root:

```bash
python -m pip install -e .
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use **Load sample** to populate the form with simulated values and try a prediction. This sample checks the app flow; it is not a real production reading. Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The model is loaded at application startup. Startup reports an error if the model file is missing or its expected feature names do not match the API. Input validation requires `wine_type` to be `red` or `white` and checks broad numeric bounds.

## API

- `GET /api/health` — reports whether the model is ready.
- `POST /api/predict` — returns a predicted `quality_score`.
- `POST /predict/` — compatibility alias for the original prediction route.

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

## Run with Docker

Build the image and start the app:

```bash
docker build -t wine-quality-predictor:local .
docker run --rm -p 8000:8000 wine-quality-predictor:local
```

Then open [http://localhost:8000](http://localhost:8000). If Docker requires elevated access on your machine, prefix **each** command with `sudo`. The `.dockerignore` file leaves the notebook, tests, virtual environment, and local MLflow tracking data out of the image build context.

## Deploy to Vercel

The FastAPI entry point and static asset handling are configured in `pyproject.toml`. With Node.js installed, authenticate and deploy from the project root:

```bash
npm install --global vercel
vercel login
vercel
vercel --prod
```

The first `vercel` command links the directory to a Vercel project and creates a preview deployment. `vercel --prod` publishes the production deployment. Check `/api/health` on the deployment URL; it should report `"model": "ready"`.

## Tests

Run the app tests with:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- The source CSV is absent, so the notebook results cannot be reproduced from this repository alone.
- The recorded metrics depend on the dataset and split used when the notebook was run. Validate the current model against fresh, representative production samples before operational use.
- Average error metrics do not mean every prediction meets the ±0.5-point target; the notebook reports one test example outside it.
- The app returns a regression point estimate, not a confidence interval. Linear regression is not constrained to return a score between 1 and 10.
