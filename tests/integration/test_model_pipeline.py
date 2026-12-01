"""Integration tests verifying preprocessor + ModelService end-to-end."""

from app.models.schemas import MeatProductionInput
from app.utils.model_loader import ModelService
from app.utils.preprocessor import preprocessor


def test_model_service_loads_and_predicts(resolved_model_paths, valid_payload):
    """Loads artifacts from disk and runs preprocessing -> XGBoost inference."""
    service = ModelService()
    service.load()

    assert service.is_loaded is True
    assert len(service.classes) == 37

    features_df = preprocessor.to_dataframe(MeatProductionInput(**valid_payload))
    results = service.predict_dataframe(features_df, top_k=3)

    assert len(results) == 1
    prediction = results[0]
    assert prediction.predicted_country in service.classes
    assert prediction.predicted_country in prediction.top_predictions
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.features_used) == 16
