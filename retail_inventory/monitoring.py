"""Is the system still working as well as when it was tested? Compares the newest period with the reference:
forecast error and bias, how well the stockout probabilities match what happened, and whether the model's inputs have shifted."""
import numpy as np

from . import stockout_model as sm
from .tools import forecast as demand

REFERENCE_DAY, CURRENT_DAY = 1857, demand.DEFAULT_CUTOFF
LIMITS = {'wape_increase': 0.15, 'absolute_bias': 0.15, 'brier_increase': 0.02, 'psi': 0.2}


def psi(reference, current, bins=10):
    """Population stability index: 0 = same distribution, above 0.2 = a clear shift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    b = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def judge(report):
    """The reasons to retrain (an empty list when everything is within the limits)."""
    reasons = []
    f, s = report.get('forecast'), report.get('stockout')
    if f:
        if f['wape_now'] > f['wape_reference'] * (1 + LIMITS['wape_increase']):
            reasons.append(f"forecast error rose from {f['wape_reference']:.3f} to {f['wape_now']:.3f}")
        if abs(f['bias_now']) > LIMITS['absolute_bias']:
            reasons.append(f"forecasts are off by {f['bias_now']:+.0%} on average")
    if s and s['brier_now'] > s['brier_reference'] + LIMITS['brier_increase']:
        reasons.append(f"stockout probabilities got worse (Brier {s['brier_reference']:.3f} to {s['brier_now']:.3f})")
    shifted = [name for name, value in (report.get('drift') or {}).items() if value > LIMITS['psi']]
    if shifted:
        reasons.append(f'model inputs shifted: {", ".join(shifted)}')
    return reasons


def run():
    report = {'reference_day': REFERENCE_DAY, 'current_day': CURRENT_DAY}
    saved = demand.saved_weights()
    if saved:
        *earlier, now = saved['per_origin']
        report['forecast'] = {'wape_reference': float(np.mean([o['wape_28d'] for o in earlier])), 'wape_now': now['wape_28d'], 'bias_now': now['bias']}
    before, today = sm.load_arrays(REFERENCE_DAY), sm.load_arrays(CURRENT_DAY)
    window_before, window_now = sm.window_for(before['lead_mean'], sm.REVIEW_DAYS), sm.window_for(today['lead_mean'], sm.REVIEW_DAYS)
    X_before, X_now = sm.base_features(before, window_before), sm.base_features(today, window_now)
    report['drift'] = {name: round(psi(X_before[name].to_numpy(), X_now[name].to_numpy()), 4) for name in X_now.columns}
    model = sm.load_model()
    if model and model.get('backtest'):
        held = sm.subset(today, today['ids']['item_id'].map(sm.is_test_item).to_numpy())
        rng = np.random.default_rng(7)
        parts = [sm.hypothetical_orders(held, k, 0, rng, review_days=sm.REVIEW_DAYS) for k in sm.SCORED_K]
        probabilities = np.concatenate([sm.predict_model(model, X) for X, _, _ in parts])
        report['stockout'] = {'brier_reference': model['backtest']['brier_model'], 'brier_now': sm.scores(np.concatenate([p[1] for p in parts]), probabilities)['brier']}
    report['retrain_reasons'] = judge(report)
    return report
