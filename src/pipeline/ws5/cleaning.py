"""Customer order cleaning — centralized in WS1 (`src.pipeline.ws1.orders`).

Re-exported here for backward compatibility with WS5 imports and notebooks.
"""

from ..ws1 import clean_customer_orders

__all__ = ["clean_customer_orders"]
