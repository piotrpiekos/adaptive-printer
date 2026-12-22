"""Run the unmodified src/evaluate.py with a reproducible file order.

evaluate.py visits the files in os.listdir() order and draws the test
trajectories from one seeded random stream, so its result depends on the file
system. Sorting the listing makes the run repeatable.

With FAST_FOREST=1 (default) the random forests are read from a cache. The
planner only queries integer positions, so every (position, direction) input is
predicted once per fitted forest, by scikit-learn itself. FAST_FOREST=0 calls
predict() at every step as upstream does; both give the same numbers.
"""
import os
import runpy
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

_listdir = os.listdir


def sorted_listdir(path="."):
    return sorted(_listdir(path))


class CachedForest(RandomForestRegressor):
    """RandomForestRegressor that remembers the rows it has predicted."""

    def fit(self, X, y, sample_weight=None):
        self.cache_ = {}
        return super().fit(X, y, sample_weight)

    def predict(self, X):
        rows = [tuple(row) for row in np.asarray(X, dtype=float)]
        missing = [row for row in dict.fromkeys(rows) if row not in self.cache_]
        if missing:
            wanted = dict.fromkeys(missing)
            # Predict the neighbourhood too: the next steps will ask for it.
            for row in missing:
                if len(row) == 1:
                    wanted.update(((row[0] + d,), None) for d in range(-30, 31))
                else:
                    wanted.update(
                        (((row[0] + dx) % 200, (row[1] + dy) % 200) + row[2:], None)
                        for dx in range(-8, 9) for dy in range(-8, 9))
            new = [row for row in wanted if row not in self.cache_]
            values = super().predict(np.array(new))
            self.cache_.update(zip(new, values))
        return np.array([self.cache_[row] for row in rows])


def main():
    os.listdir = sorted_listdir
    sys.path.insert(0, os.getcwd())
    if os.environ.get("FAST_FOREST", "1") == "1":
        from src.models import simple_ml
        simple_ml.RandomForestRegressor = CachedForest
    sys.argv = ["src/evaluate.py", "--model", sys.argv[1]]
    runpy.run_path("src/evaluate.py", run_name="__main__")


if __name__ == "__main__":
    main()
