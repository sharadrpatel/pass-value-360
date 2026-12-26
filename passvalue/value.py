"""What is a completed (or lost) pass to a given teammate worth, in expected goals over the next 15 s?"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor

from .features import VALUE_COLUMNS


class ValueModel:
    """Separate regressions for passes that arrived and passes that were lost.

    The target is own minus opponent xG in the 15 s after the pass. A lost pass is valued at the
    intended receiver's position, so both outcomes are available for options nobody tried.
    """

    def fit(self, X, names, target_rows, complete, y, seed=0):
        self.cols = [names.index(c) for c in VALUE_COLUMNS]
        Z = X[target_rows][:, self.cols]
        self.models = {}
        for outcome in (True, False):
            m = complete == outcome
            self.models[outcome] = LGBMRegressor(
                n_estimators=200, learning_rate=0.03, num_leaves=12, min_child_samples=400, subsample=0.7,
                subsample_freq=1, reg_lambda=20.0, random_state=seed, n_jobs=2, verbose=-1).fit(Z[m], y[m])
        return self

    def __call__(self, X, mask):
        """(value if completed, value if lost), both N x 22 with NaN where there is no teammate."""
        out = []
        for outcome in (True, False):
            v = np.full(mask.shape, np.nan)
            v[mask] = self.models[outcome].predict(X[mask][:, self.cols])
            out.append(v)
        return out


def expected_value(p_arrive, if_complete, if_lost):
    return p_arrive * if_complete + (1 - p_arrive) * if_lost
