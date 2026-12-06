"""
Baseline model using traditional ML approaches.
Provides fast training and inference for comparison with transformer models.
"""

import logging
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

logger = logging.getLogger(__name__)


class BaselineClassifier:
    """
    Baseline multi-label classifier using TF-IDF and Logistic Regression.
    Fast to train and provides a good baseline for comparison.
    """
    
    def __init__(
        self,
        max_features: int = 50000,
        ngram_range: tuple = (1, 2),
        C: float = 4.0,
        class_weight: str = "balanced",
        max_iter: int = 1000,
    ):
        """
        Initialize baseline classifier.
        
        Args:
            max_features: Maximum number of features for TF-IDF
            ngram_range: N-gram range for TF-IDF
            C: Inverse regularization strength for Logistic Regression
            class_weight: Class weight strategy
            max_iter: Maximum iterations for Logistic Regression
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.num_labels: Optional[int] = None
        
        # TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\w{1,}',
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,
        )
        
        # Multi-output Logistic Regression
        base_classifier = LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=max_iter,
            solver='lbfgs',
            random_state=42,
        )
        
        self.classifier = MultiOutputClassifier(base_classifier, n_jobs=-1)
        
        self.is_fitted = False
    
    def fit(self, texts: List[str], labels: np.ndarray) -> "BaselineClassifier":
        """
        Train the baseline classifier.
        
        Args:
            texts: List of text strings
            labels: Array of shape (n_samples, n_labels)
            
        Returns:
            Self
        """
        logger.info("Training baseline classifier...")
        
        # Vectorize texts
        logger.info(f"Vectorizing {len(texts)} texts...")
        X = self.vectorizer.fit_transform(texts)
        logger.info(f"Feature matrix shape: {X.shape}")
        
        # Train classifier
        logger.info("Training multi-output logistic regression...")
        self.classifier.fit(X, labels)
        
        self.num_labels = len(self.classifier.estimators_)
        self.is_fitted = True
        logger.info("Baseline classifier training completed!")
        
        return self
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Predict probabilities for texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of shape (n_samples, n_labels) with probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        if not texts:
            n_labels = self.num_labels or len(self.classifier.estimators_)
            return np.empty((0, n_labels), dtype=float)
        
        X = self.vectorizer.transform(texts)
        
        # Get probabilities for each label
        # MultiOutputClassifier returns a list of probability arrays
        proba_list = []
        for estimator in self.classifier.estimators_:
            proba = estimator.predict_proba(X)[:, 1]  # Probability of positive class
            proba_list.append(proba)
        
        # Stack probabilities
        proba = np.column_stack(proba_list)
        
        return proba
    
    def predict(self, texts: List[str], threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels for texts.
        
        Args:
            texts: List of text strings
            threshold: Classification threshold
            
        Returns:
            Array of shape (n_samples, n_labels) with binary predictions
        """
        proba = self.predict_proba(texts)
        return (proba >= threshold).astype(int)
    
    def get_feature_importance(self, label_names: List[str], top_n: int = 20) -> dict:
        """
        Get top features for each label.
        
        Args:
            label_names: Names of the labels
            top_n: Number of top features to return
            
        Returns:
            Dictionary mapping label names to top features
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        feature_names = self.vectorizer.get_feature_names_out()
        importance_dict = {}
        
        for idx, (label_name, estimator) in enumerate(zip(label_names, self.classifier.estimators_)):
            # Get coefficients
            coef = estimator.coef_[0]
            
            # Get top positive features
            top_positive_idx = np.argsort(coef)[-top_n:][::-1]
            top_positive = [(feature_names[i], coef[i]) for i in top_positive_idx]
            
            # Get top negative features
            top_negative_idx = np.argsort(coef)[:top_n]
            top_negative = [(feature_names[i], coef[i]) for i in top_negative_idx]
            
            importance_dict[label_name] = {
                'positive': top_positive,
                'negative': top_negative,
            }
        
        return importance_dict
    
    def save_model(self, path: str) -> None:
        """Save model to disk."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Cannot save.")
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer and classifier
        joblib.dump(self.vectorizer, path / "vectorizer.pkl")
        joblib.dump(self.classifier, path / "classifier.pkl")
        
        # Save config
        config = {
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'C': self.C,
            'class_weight': self.class_weight,
            'max_iter': self.max_iter,
            'num_labels': self.num_labels or len(self.classifier.estimators_),
        }
        joblib.dump(config, path / "config.pkl")
        
        logger.info(f"Baseline model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str) -> "BaselineClassifier":
        """Load model from disk."""
        path = Path(path)
        
        # Load config
        config = joblib.load(path / "config.pkl")
        
        # Create instance
        model = cls(
            max_features=config['max_features'],
            ngram_range=config['ngram_range'],
            C=config.get('C', 4.0),
            class_weight=config.get('class_weight', 'balanced'),
            max_iter=config.get('max_iter', 1000),
        )
        
        # Load vectorizer and classifier
        model.vectorizer = joblib.load(path / "vectorizer.pkl")
        model.classifier = joblib.load(path / "classifier.pkl")
        model.num_labels = config.get('num_labels', len(model.classifier.estimators_))
        model.is_fitted = True
        
        logger.info(f"Baseline model loaded from {path}")
        return model
