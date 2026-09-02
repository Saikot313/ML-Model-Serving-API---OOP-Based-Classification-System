"""
model.py
--------
Object-Oriented wrapper around a scikit-learn classifier.

This module demonstrates OOP software engineering practice:
- Encapsulation of model state (trained model, scaler, metadata)
- Clear public methods: train(), predict(), evaluate(), save(), load()
- Input validation before prediction
- Separation of concerns from the API layer (main.py)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class InvalidInputError(ValueError):
    """Raised when prediction input does not match the expected schema."""


@dataclass
class ModelMetadata:
    """Simple value object holding metadata about the trained model."""

    feature_names: list[str] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)
    n_features: int = 0
    trained: bool = False
    metrics: dict[str, float] = field(default_factory=dict)


class BreastCancerRiskModel:
    """
    OOP wrapper around a RandomForestClassifier trained on the
    scikit-learn breast cancer diagnostic dataset.

    Public API:
        model = BreastCancerRiskModel()
        model.train()
        result = model.predict(feature_dict)
        metrics = model.evaluate()
        model.save(path)
        model = BreastCancerRiskModel.load(path)
    """

    MODEL_FILENAME = "model.joblib"
    SCALER_FILENAME = "scaler.joblib"
    META_FILENAME = "metadata.json"

    def __init__(self, random_state: int = 42) -> None:
        self._random_state = random_state
        self._model: RandomForestClassifier | None = None
        self._scaler: StandardScaler | None = None
        self._metadata = ModelMetadata()
        self._X_test: np.ndarray | None = None
        self._y_test: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self, test_size: float = 0.2) -> ModelMetadata:
        """Load the dataset, fit the scaler + classifier, and store test split."""
        data = load_breast_cancer()
        X, y = data.data, data.target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self._random_state, stratify=y
        )

        self._scaler = StandardScaler()
        X_train_scaled = self._scaler.fit_transform(X_train)
        X_test_scaled = self._scaler.transform(X_test)

        self._model = RandomForestClassifier(
            n_estimators=200, random_state=self._random_state
        )
        self._model.fit(X_train_scaled, y_train)

        self._X_test = X_test_scaled
        self._y_test = y_test

        self._metadata = ModelMetadata(
            feature_names=list(data.feature_names),
            target_names=list(data.target_names),
            n_features=X.shape[1],
            trained=True,
        )
        self._metadata.metrics = self.evaluate()
        return self._metadata

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self) -> dict[str, float]:
        """Compute accuracy, F1, and ROC-AUC on the held-out test split."""
        self._ensure_trained()
        preds = self._model.predict(self._X_test)
        proba = self._model.predict_proba(self._X_test)[:, 1]

        return {
            "accuracy": round(float(accuracy_score(self._y_test, preds)), 4),
            "f1_score": round(float(f1_score(self._y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(self._y_test, proba)), 4),
        }

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """
        Validate input against the expected feature schema, then return
        a prediction with class label and probability.
        """
        self._ensure_trained()
        self._validate_input(features)

        ordered_values = [features[name] for name in self._metadata.feature_names]
        X = np.array(ordered_values, dtype=float).reshape(1, -1)
        X_scaled = self._scaler.transform(X)

        pred_class = int(self._model.predict(X_scaled)[0])
        pred_proba = float(self._model.predict_proba(X_scaled)[0][pred_class])

        return {
            "predicted_class": self._metadata.target_names[pred_class],
            "confidence": round(pred_proba, 4),
        }

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: str) -> None:
        """Persist model, scaler, and metadata to disk."""
        self._ensure_trained()
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self._model, os.path.join(directory, self.MODEL_FILENAME))
        joblib.dump(self._scaler, os.path.join(directory, self.SCALER_FILENAME))
        with open(os.path.join(directory, self.META_FILENAME), "w") as f:
            json.dump(self._metadata.__dict__, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "BreastCancerRiskModel":
        """Load a previously saved model from disk."""
        instance = cls()
        instance._model = joblib.load(os.path.join(directory, cls.MODEL_FILENAME))
        instance._scaler = joblib.load(os.path.join(directory, cls.SCALER_FILENAME))
        with open(os.path.join(directory, cls.META_FILENAME)) as f:
            meta_dict = json.load(f)
        instance._metadata = ModelMetadata(**meta_dict)
        return instance

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _ensure_trained(self) -> None:
        if self._model is None or not self._metadata.trained:
            raise RuntimeError("Model has not been trained or loaded yet.")

    def _validate_input(self, features: dict[str, float]) -> None:
        expected = set(self._metadata.feature_names)
        received = set(features.keys())

        missing = expected - received
        unexpected = received - expected

        if missing:
            raise InvalidInputError(f"Missing required features: {sorted(missing)}")
        if unexpected:
            raise InvalidInputError(f"Unexpected features provided: {sorted(unexpected)}")

        for key, value in features.items():
            if not isinstance(value, (int, float)):
                raise InvalidInputError(f"Feature '{key}' must be numeric, got {type(value)}")

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata
