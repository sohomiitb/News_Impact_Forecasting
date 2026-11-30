import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np, pandas as pd, pytest
from metrics import regression_metrics, check_table, diebold_mariano
from labels import make_labels
from features import causal_sentiment

def test_rmse_is_sqrt_mse():
    m = regression_metrics([1, 2, 3], [1.5, 2, 2]); assert m["RMSE"] == pytest.approx(m["MSE"] ** .5)

def test_check_table_rejects_inconsistent():
    bad = pd.DataFrame({"MSE": [4.9675], "RMSE": [2.1964]})
    with pytest.raises(ValueError): check_table(bad)
    check_table(pd.DataFrame({"MSE": [4.9675], "RMSE": [4.9675 ** .5]}))

def test_labels_cover_all():
    lab = make_labels(np.array([.05, -.05, 0.0, .01]), .03); assert list(lab) == ["positive", "negative", "neutral", "neutral"]

def test_sentiment_is_causal():
    dates = list(pd.bdate_range("2019-01-01", periods=10))
    d1 = pd.DataFrame({"date": [dates[6]], "sent": [0.9], "n_news": [1]})
    d2 = pd.concat([d1, pd.DataFrame({"date": [dates[8]], "sent": [-0.9], "n_news": [1]})])
    s1, _ = causal_sentiment(dates, d1); s2, _ = causal_sentiment(dates, d2)
    assert np.allclose(s1[:9], s2[:9])          # later news cannot change earlier values
    assert (s1[:7] == 0).all()                  # zero before any news (with lag)

def test_dm_detects_better_model():
    rng = np.random.default_rng(0); e2 = rng.normal(size=500); e1 = e2 * 3
    dm, p = diebold_mariano(e2, e1); assert dm < 0 and p < 0.01
