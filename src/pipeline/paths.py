"""Shared workspace path resolution supporting both `Data/Raw` and `Data/Project Data-20261203`."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("HHM_ROOT", Path(__file__).resolve().parents[2]))

SNAPSHOTS_FILENAME = "product_snapshots_bruxelles_2024-01_2026-08.parquet"
PICKUP_ORDERS_FILENAME = "pickup_point_orders_2024-01_2026-08.parquet"
CUSTOMER_ORDERS_FILENAME = "customer_orders_2024-01_2026-08.parquet"
PRODUCT_REF_FILENAME = "product_reference.parquet"


def resolve_raw_dir(root: Path = ROOT) -> Path:
    """Return the first existing raw data directory (`Data/Raw` or `Data/Project Data-20261203`)."""
    candidates = [
        root / "Data" / "Raw",
        root / "Data" / "Project Data-20261203",
    ]
    for path in candidates:
        if path.exists() and any(path.glob("*.parquet")):
            return path
    return candidates[0]


def resolve_cleaned_dir(root: Path = ROOT) -> Path:
    """Return `Data/Cleaned data` (or `Data/processed` if legacy exports exist only there)."""
    for name in ("Cleaned data", "processed"):
        candidate = root / "Data" / name
        if (candidate / "dispo.parquet").exists() or (candidate / "ws5_clients.parquet").exists():
            return candidate
    return root / "Data" / "Cleaned data"
