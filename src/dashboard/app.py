"""Unified HHM Dashboard — Workstream 1 (Availability), 5 (Customer Behaviour) & 6 (Products bought together).

Run from the repository root:
    streamlit run src/dashboard/app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard import ws1, ws5, ws6
from src.pipeline.paths import resolve_cleaned_dir

CLEANED_DIR = resolve_cleaned_dir(ROOT)

st.set_page_config(page_title="HHM – Operations & Customers", layout="wide")

if not ws1.has_exports(CLEANED_DIR) and not ws5.has_exports(CLEANED_DIR) and not ws6.has_exports(CLEANED_DIR):
    st.error(f"No files found in {CLEANED_DIR}. Run Dagster first (`dagster dev -m src.pipeline.definitions`) or the notebooks.")
    st.stop()

st.title("Happy Hours Market – Availability, Customer Behaviour & Products Bought Together")

ws1_state = ws1.render_sidebar_ws1(CLEANED_DIR)
ws5_state = ws5.render_sidebar_ws5(CLEANED_DIR)
ws6_state = ws6.load_state_ws6(CLEANED_DIR)

onglets = st.tabs(ws1.WS1_TAB_LABELS + ws5.WS5_TAB_LABELS + ws6.WS6_TAB_LABELS)
n1, n5 = len(ws1.WS1_TAB_LABELS), len(ws5.WS5_TAB_LABELS)
ws1.render_ws1_tabs(onglets[:n1], ws1_state)
ws5.render_ws5_tabs(onglets[n1:n1 + n5], ws5_state)
ws6.render_ws6_tabs(onglets[n1 + n5:], ws6_state)
