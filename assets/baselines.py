import numpy as np
from types import SimpleNamespace
fc3=SimpleNamespace(prior_bin_s=10.,gbm_train_samples=1500000,gbm_iter=300)
SMOKE=False
def _rows(cells, names):
    return np.concatenate([np.column_stack([x[:, 0], x[:, 1], x[:, 2], x[:, 3], np.asarray(s, np.float64)]) for n in names for (x, s) in zip(*cells[n])]).astype(np.float64)

class TimePrior:
    """SoC as a function of the time since the record start only: mean label per time bin of the training records"""

    def fit(self, cells, names):
        A = _rows(cells, names)
        b = (A[:, 3] // fc3.prior_bin_s).astype(int)
        nb = int(b.max()) + 1
        cnt = np.bincount(b, minlength=nb)
        m = np.bincount(b, weights=A[:, 4], minlength=nb) / np.maximum(cnt, 1)
        last = m[np.argmax(cnt > 0)]
        for k in range(nb):
            if cnt[k] > 0:
                last = m[k]
            else:
                m[k] = last
        self.m = m
        return self

    def predict(self, x):
        return self.m[np.clip((x[:, 3] // fc3.prior_bin_s).astype(int), 0, len(self.m) - 1)]

class GBM:

    def __init__(self, feats):
        self.feats = list(feats)

    def fit(self, cells, names, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        A = _rows(cells, names)
        rng = np.random.default_rng(seed)
        if len(A) > fc3.gbm_train_samples:
            A = A[rng.choice(len(A), fc3.gbm_train_samples, replace=False)]
        self.m = HistGradientBoostingRegressor(max_iter=30 if SMOKE else fc3.gbm_iter, random_state=seed).fit(A[:, self.feats], A[:, 4])
        self.n_train = int(len(A))
        return self

    def predict(self, x):
        return self.m.predict(np.asarray(x, np.float64)[:, self.feats])
