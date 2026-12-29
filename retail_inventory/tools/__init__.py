"""The tools: plain Python functions that return a dict and never raise. They register themselves in TOOLS."""
from .forecast import (classify_series, forecast_demand, forecast_range, get_recent_sales, TOOLS, call_tool)   # noqa: F401
from .inventory import get_inventory, recommend_order                                                           # noqa: F401
from .decision import decide_order                                                                              # noqa: F401
