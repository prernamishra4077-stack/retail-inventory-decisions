"""Time-based validation of the stockout model: learn from earlier dates, score on a later one. (The product-based test, on items never
seen in training, is `python main.py stockout-backtest`.)"""
import numpy as np
import pandas as pd

from .. import stockout_model as sm

TRAIN_CUTOFFS = (1829, 1857)        # their 28 following days all end before the test date
TEST_CUTOFF = 1913


def evaluate(progress=print):
    parts, labels = [], []
    for i, cutoff in enumerate(TRAIN_CUTOFFS):
        a = sm.load_arrays(cutoff)
        train = ~a['ids']['item_id'].map(sm.is_test_item).to_numpy()
        X, y = sm.build_training(sm.subset(a, train), seed=10 + i)
        parts.append(X)
        labels.append(y)
        progress(f'  learned from day {cutoff}: {len(y):,} rows')
    model = sm.fit_boosting(pd.concat(parts, ignore_index=True), np.concatenate(labels))
    test = sm.load_arrays(TEST_CUTOFF)
    unseen = test['ids']['item_id'].map(sm.is_test_item).to_numpy()
    out = {'train_days': list(TRAIN_CUTOFFS), 'test_day': TEST_CUTOFF}
    for name, mask in (('later_period_same_items', ~unseen), ('later_period_unseen_items', unseen)):
        rng = np.random.default_rng(7)
        frames = [sm.hypothetical_orders(sm.subset(test, mask), k, 0, rng, review_days=sm.REVIEW_DAYS) for k in sm.SCORED_K]
        y = np.concatenate([f[1] for f in frames])
        p = model.predict(pd.concat([f[0] for f in frames], ignore_index=True))
        out[name] = {'rows': int(len(y)), **sm.scores(y, p)}
    return out
