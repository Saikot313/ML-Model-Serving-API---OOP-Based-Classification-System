"""
test_model.py
-------------
Unit tests for the BreastCancerRiskModel OOP class.
Run with: pytest tests/ -v
"""

import pytest

from app.model import BreastCancerRiskModel, InvalidInputError


@pytest.fixture(scope="module")
def trained_model() -> BreastCancerRiskModel:
    model = BreastCancerRiskModel()
    model.train()
    return model


def test_train_sets_trained_flag(trained_model: BreastCancerRiskModel) -> None:
    assert trained_model.metadata.trained is True


def test_train_produces_expected_feature_count(trained_model: BreastCancerRiskModel) -> None:
    assert trained_model.metadata.n_features == 30
    assert len(trained_model.metadata.feature_names) == 30


def test_evaluate_returns_reasonable_metrics(trained_model: BreastCancerRiskModel) -> None:
    metrics = trained_model.evaluate()
    assert 0.8 <= metrics["accuracy"] <= 1.0
    assert 0.8 <= metrics["roc_auc"] <= 1.0


def test_predict_returns_valid_class(trained_model: BreastCancerRiskModel) -> None:
    sample = {name: 1.0 for name in trained_model.metadata.feature_names}
    result = trained_model.predict(sample)
    assert result["predicted_class"] in trained_model.metadata.target_names
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_missing_feature_raises(trained_model: BreastCancerRiskModel) -> None:
    incomplete = {name: 1.0 for name in trained_model.metadata.feature_names[:-1]}
    with pytest.raises(InvalidInputError):
        trained_model.predict(incomplete)


def test_predict_unexpected_feature_raises(trained_model: BreastCancerRiskModel) -> None:
    sample = {name: 1.0 for name in trained_model.metadata.feature_names}
    sample["not_a_real_feature"] = 5.0
    with pytest.raises(InvalidInputError):
        trained_model.predict(sample)


def test_predict_non_numeric_value_raises(trained_model: BreastCancerRiskModel) -> None:
    sample = {name: 1.0 for name in trained_model.metadata.feature_names}
    first_key = trained_model.metadata.feature_names[0]
    sample[first_key] = "not_a_number"
    with pytest.raises(InvalidInputError):
        trained_model.predict(sample)


def test_predict_before_train_raises() -> None:
    fresh_model = BreastCancerRiskModel()
    with pytest.raises(RuntimeError):
        fresh_model.predict({})


def test_save_and_load_roundtrip(trained_model: BreastCancerRiskModel, tmp_path) -> None:
    save_dir = tmp_path / "saved_model"
    trained_model.save(str(save_dir))

    loaded = BreastCancerRiskModel.load(str(save_dir))
    assert loaded.metadata.trained is True
    assert loaded.metadata.feature_names == trained_model.metadata.feature_names

    sample = {name: 1.0 for name in loaded.metadata.feature_names}
    result = loaded.predict(sample)
    assert result["predicted_class"] in loaded.metadata.target_names
