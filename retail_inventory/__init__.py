"""Retail inventory decisions: forecasting tools, checked agents, audit trail, review queue."""
from .tools import (classify_series, forecast_demand, forecast_range, get_recent_sales,   # noqa: F401
                    get_inventory, recommend_order, decide_order, TOOLS, call_tool)

__version__ = '0.1.0'
