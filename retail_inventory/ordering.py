"""How many units to hold: order up to a level S, chosen one unit at a time by comparing what that unit can earn with what it can cost.

  A unit is worth having when   margin x (chance it is needed before the next delivery could replace it)
                            >=  storage until the next order  +  unit cost x (chance it is still unsold when it expires).
The shelf life of a new unit starts the day it is delivered, not the day it is ordered.

Stock left at the end of a week is not waste: it sells the week after. Only a unit that outlives its shelf life is lost."""
import numpy as np

from .tools import forecast as demand

SCENARIOS = 2000
LATE_DAYS = 5
HOLDING_RATE = 0.25
MAX_SHELF_WINDOW = 90          # demand is not looked at further ahead than this


def lead_samples(mean, std, on_time, rng, n=SCENARIOS):
    lead = np.maximum(1, np.round(rng.normal(mean, std, n))).astype(int)
    return lead + np.where(rng.random(n) > on_time, LATE_DAYS, 0)


def demand_samples(y, daily, days, rng, history_days=91):
    """One possible total demand for each entry of `days` (a length in days): the forecast for that length plus how much
    totals of about that length moved around their average in the recent past."""
    daily = np.asarray(daily, float)
    out = np.zeros(len(days))
    for length in np.unique(days):
        pick = days == length
        total = float(np.sum(demand.daily_for_window(daily, int(length))))
        totals = demand.window_totals(y[-max(history_days, int(length) + 28):], int(min(length, max(1, len(y) // 2))))
        mean = float(totals.mean()) if len(totals) else 0.0
        scale = total / mean if mean >= 1.0 else 1.0
        out[pick] = np.maximum(0.0, total + (rng.choice(totals, int(pick.sum())) - mean) * scale) if len(totals) else total
    return out


def units_worth_ordering(need, sellable, margin, unit_cost, holding):
    """The largest order whose last unit is still worth having.
    need: sampled demand, after the delivery lands, that the stock left by then cannot meet. sellable: sampled number of new units that can be sold before they expire."""
    need, sellable = np.sort(need), np.sort(sellable)
    low, high = 0, int(np.ceil(need[-1])) + 1
    while low < high:
        middle = (low + high + 1) // 2
        used = 1.0 - np.searchsorted(need, middle, 'left') / len(need)                       # chance demand reaches this unit
        unsold = np.searchsorted(sellable, middle, 'left') / len(sellable)                 # chance it is never reached before expiring
        if margin * used >= holding + unit_cost * unsold:
            low = middle
        else:
            high = middle - 1
    return low


class Costs:
    """Everything needed to price any order for one item on one day. The same item and day always get the same imagined demand.
    Sales lost before a delivery lands are gone (no back-orders), so an order only helps with demand after it arrives."""

    def __init__(self, y, daily, lead_mean, lead_std, on_time, review_days, shelf_life, unit_cost, sell_price, seed, missed_sale_multiplier=1.0,
                 waste_multiplier=1.0, holding_multiplier=1.0, history_days=91):
        rng = np.random.default_rng(seed)
        lead = lead_samples(lead_mean, lead_std, on_time, rng)
        days = lead + int(review_days)
        self.protection = demand_samples(y, daily, days, rng, history_days)         # demand until the next order could replace stock
        window = int(min(shelf_life or MAX_SHELF_WINDOW, MAX_SHELF_WINDOW))
        self.shelf = demand_samples(y, daily, np.full(SCENARIOS, window), rng, history_days)        # for the stock already here (its age is not known)
        self.after = demand_samples(y, daily, np.full(SCENARIOS, window), rng, history_days)        # demand in the shelf life that starts at delivery
        self.before_slow = self.protection * lead / days                            # demand before a standard and a fast delivery lands
        self.before_fast = self.protection * np.maximum(1, np.ceil(lead / 2)) / days
        self.margin = (sell_price - unit_cost) * missed_sale_multiplier
        self.unit_cost, self.unsold_cost = unit_cost, unit_cost * waste_multiplier
        self.holding = unit_cost * HOLDING_RATE * holding_multiplier * review_days / 365

    def _need(self, position, expedite):
        before = self.before_fast if expedite else self.before_slow
        return before, np.maximum(self.protection - before - np.maximum(position - before, 0), 0)

    def _sellable(self, position, before):
        """New units that can sell before they expire: demand in their shelf life, after the older stock still there has gone first."""
        older = np.maximum(position - np.maximum(position - self.shelf, 0) - before, 0)
        return np.maximum(self.after - older, 0)

    def units_worth_ordering(self, position):
        before, need = self._need(position, False)
        return units_worth_ordering(need, self._sellable(position, before), self.margin, self.unsold_cost, self.holding)

    def money(self, position, received, expedite=False, premium=0.15, paid=None):
        """Estimated cost until the next order could help: missed sales + units that will expire + storage + the fast-delivery extra.
        position: units on hand and on order; received: units expected from this order; paid: units ordered (the premium is on these)."""
        stock = position + received
        before, need = self._need(position, expedite and received > 0)
        lost = np.maximum(before - position, 0) + np.maximum(need - received, 0)
        fast_extra = (received if paid is None else paid) * self.unit_cost * premium if expedite and received > 0 else 0.0
        out = {'lost_margin': float(lost.mean()) * self.margin, 'waste_cost': float((np.maximum(position - self.shelf, 0) + np.maximum(received - self._sellable(position, before), 0)).mean()) * self.unsold_cost,
               'holding_cost': float(np.maximum(stock - self.protection, 0).mean()) * self.holding, 'expedite_cost': float(fast_extra)}
        out['expected_cost'] = sum(out.values())
        # what physically happens in the same futures: sales missed and units still there when the next order could replace them
        missed = np.maximum(before - position, 0) + np.maximum(need - received, 0)
        left = np.maximum(np.maximum(position - before, 0) + received - (self.protection - before), 0)
        short = missed >= 1
        probability = float(short.mean())
        out.update(stockout_prob=probability, stockout_prob_sim=probability, expected_lost_units=float(missed.mean()), expected_leftover_units=float(left.mean()),
                   leftover_if_surplus=float(left[~short].mean()) if (~short).any() else 0.0, lost_units_if_short=float(missed[short].mean()) if short.any() else 0.0)
        return out
