"""Transformasi fitur Exp B2 (juga ditulis ulang di dalam notebook agar notebook mandiri)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import Normalizer

SEMANTIC_DOMAINS = {
    "dom_sports": ["basketball", "football", "soccer", "softball", "volleyball", "swimming", "cheerleading", "baseball", "tennis", "sports"],
    "dom_appearance": ["cute", "sex", "sexy", "hot", "kissed", "hair", "dress", "blonde"],
    "dom_music": ["dance", "band", "marching", "music", "rock"],
    "dom_shopping": ["mall", "shopping", "clothes", "hollister", "abercrombie"],
    "dom_religion": ["god", "church", "jesus", "bible"],
    "dom_risk": ["die", "death", "drunk", "drugs"],
}

class DomainL2(BaseEstimator, TransformerMixin):
    """Rata-rata log1p per domain, lalu normalisasi L2 per baris."""
    def __init__(self, features=None):
        self.features = features
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        L1 = np.log1p(np.asarray(X, dtype=float))
        idx = [[self.features.index(f) for f in fs] for fs in SEMANTIC_DOMAINS.values()]
        D = np.column_stack([L1[:, i].mean(axis=1) for i in idx])
        return Normalizer().fit_transform(D)
