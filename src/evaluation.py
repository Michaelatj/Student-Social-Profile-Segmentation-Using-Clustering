import numpy as np

def eta2(values, labels):
    """Porsi variansi total minat yang dijelaskan klaster (bias keaktifan)."""
    values = np.asarray(values, dtype=float); labels = np.asarray(labels)
    g = values.mean(); ss_t = ((values - g) ** 2).sum()
    return float(sum((labels == c).sum() * (values[labels == c].mean() - g) ** 2 for c in np.unique(labels)) / ss_t)
