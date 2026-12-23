import logging
import os
from typing import Any

from .features import extract_quality_features, get_feature_names
from .forest import TreeEnsemble

logger = logging.getLogger(__name__)

DEFAULT_MODEL_FILENAME = "quality_filter_v2.npz"


class ProteinQualityClassifier:
    """Random Forest classifier to predict if a protein structure is "High Quality"
    (biophysically plausible) or "Low Quality" (likely has steric clashes or
    geometry violations).

    This is a classical machine learning model (a Random Forest trained with
    scikit-learn), not a neural network or generative AI. It uses structural
    geometry features (Ramachandran statistics, steric clashes, bond-length,
    bond-angle and peptide-plane violations, radius of gyration, mean B-factor)
    as inputs.

    The bundled model is stored as plain NumPy arrays (``.npz``) and evaluated
    with NumPy, so using it needs neither scikit-learn nor pickle. See
    ``scripts/train_quality_filter.py`` for how it is trained:

    - Positive samples: generated alpha, beta, PPII and random-coil structures
      that pass the built-in validator.
    - Negative samples: coordinate noise, steric clashes, and backbones with
      scrambled or heavily drifted torsion angles (Ramachandran outliers).
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model: Any = None
        self.feature_names = get_feature_names()

        if model_path:
            self.load_model(model_path)
        else:
            # Load the default model included in the package
            default_path = os.path.join(os.path.dirname(__file__), "models", DEFAULT_MODEL_FILENAME)
            if os.path.exists(default_path):
                self.load_model(default_path)
            else:
                logger.warning("No model found at %s. Classifier is not initialized.", default_path)

    def load_model(self, path: str) -> None:
        """Load a model.

        ``.npz`` files (the bundled format) are read with NumPy only. Any other
        path is treated as a joblib-pickled scikit-learn classifier, which needs
        ``joblib`` and a compatible scikit-learn; only load pickles you trust.
        """
        if path.endswith(".npz"):
            try:
                self.model = TreeEnsemble.load(path)
            except Exception as e:
                logger.error("Failed to load quality classifier model: %s", e)
                self.model = None
                return
            if self.model.feature_names != self.feature_names:
                logger.error(
                    "Quality classifier model at %s expects features "
                    "%s, but this synth-pdb extracts %s.",
                    path,
                    self.model.feature_names,
                    self.feature_names,
                )
                self.model = None
                return
            logger.info("Loaded quality classifier model from %s", path)
            return

        try:
            import joblib
        except ImportError:
            logger.error(
                "joblib is not installed. Install synth-pdb[ai] to load .joblib quality models."
            )
            self.model = None
            return

        try:
            self.model = joblib.load(path)
            logger.info("Loaded quality classifier model from %s", path)
        except Exception as e:
            logger.error("Failed to load quality classifier model: %s", e)
            self.model = None

    def predict(self, pdb_content: str) -> tuple[bool, float, dict]:
        """Predicts quality of a PDB structure.

        Returns:
            is_good (bool): True if probability > 0.5
            probability (float): Confidence score (0.0 - 1.0)
            features (dict): The extracted feature values used for prediction

        """
        if self.model is None:
            raise RuntimeError("Classifier model is not loaded.")

        # Extract features
        features_vec = extract_quality_features(pdb_content)

        # Predict
        # Reshape to (1, n_features): models score a batch of one
        proba = self.model.predict_proba(features_vec.reshape(1, -1))[0]
        classes = list(getattr(self.model, "classes_", getattr(self.model, "classes", [0, 1])))
        prob = float(proba[classes.index(1)]) if 1 in classes else float(proba[-1])
        is_good = prob > 0.5

        # Create feature dict for debugging/logging
        feature_dict = dict(zip(self.feature_names, features_vec, strict=False))

        return is_good, prob, feature_dict
