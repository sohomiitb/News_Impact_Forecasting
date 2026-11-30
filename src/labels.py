"""Market-impact labels with a complete, training-fitted three-class rule."""
import numpy as np


def fit_threshold(ar_train, k):
    """theta = k * std of abnormal H-day returns, estimated on TRAINING rows only."""
    return float(k * np.nanstd(ar_train))


def make_labels(ar, theta):
    """Positive if AR > theta, Negative if AR < -theta, Neutral otherwise. No observations dropped."""
    lab = np.where(ar > theta, "positive", np.where(ar < -theta, "negative", "neutral"))
    return np.where(np.isnan(ar), None, lab)
