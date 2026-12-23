import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
from pydantic import ValidationError

from app.main import app, health, load_model, predict, read_root
from app.models import WineSample


SAMPLE = {
    "wine_type": "red",
    "alcohol": 10.5,
    "citric_acid": 0.27,
    "density": 0.996,
    "ph": 3.2,
    "residual_sugar": 2.2,
    "total_sulfur_dioxide": 50,
    "fixed_acidity": 7.4,
}


class WinePredictionAppTests(unittest.TestCase):
    def test_homepage_and_health_endpoint(self) -> None:
        page = read_root()
        self.assertIn("Wine Quality Predictor", Path(page.path).read_text())
        self.assertEqual(
            health(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(model=object())))),
            {"status": "ok", "model": "ready"},
        )

    def test_health_returns_503_when_model_is_unavailable(self) -> None:
        for state in (SimpleNamespace(model=None), SimpleNamespace()):
            with self.subTest(state=state):
                request = SimpleNamespace(app=SimpleNamespace(state=state))
                with self.assertRaises(HTTPException) as error:
                    health(request)
                self.assertEqual(error.exception.status_code, 503)

    def test_prediction_returns_finite_score(self) -> None:
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(model=load_model()))
        )
        for wine_type in ("red", "white"):
            with self.subTest(wine_type=wine_type):
                response = predict(
                    WineSample.model_validate({**SAMPLE, "wine_type": wine_type}),
                    request,
                )
                self.assertIsInstance(response["quality_score"], float)
                self.assertTrue(math.isfinite(response["quality_score"]))

    def test_legacy_prediction_route_remains_available(self) -> None:
        prediction_routes = {
            route.path
            for route in app.routes
            if "/predict" in route.path
        }
        self.assertIn("/api/predict", prediction_routes)
        self.assertIn("/predict/", prediction_routes)

    def test_invalid_wine_type_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            WineSample.model_validate({**SAMPLE, "wine_type": "rose"})

    def test_out_of_range_measurement_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            WineSample.model_validate({**SAMPLE, "alcohol": 30})


if __name__ == "__main__":
    unittest.main()
