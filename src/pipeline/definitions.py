"""Unified Dagster entry point combining Workstreams 1, 5 and 6.

Run from the repository root:
    dagster dev -m src.pipeline.definitions
"""

import dagster as dg

from src.pipeline.ws1_assets import GROUP_WS1, WS1_ASSETS, WS1_CHECKS
from src.pipeline.ws5_assets import GROUP_WS5, WS5_ASSETS, WS5_CHECKS
from src.pipeline.ws6_assets import GROUP_WS6, WS6_ASSETS, WS6_CHECKS

nettoyage_quotidien = dg.define_asset_job("nettoyage_quotidien", selection=dg.AssetSelection.groups(GROUP_WS1))
ws5_customer_pipeline = dg.define_asset_job(
    "ws5_customer_pipeline", selection=dg.AssetSelection.groups(GROUP_WS5).upstream()
)
ws6_produits_ensemble = dg.define_asset_job(
    "ws6_produits_ensemble", selection=dg.AssetSelection.groups(GROUP_WS6).upstream()
)
pipeline_complet = dg.define_asset_job("pipeline_complet", selection=dg.AssetSelection.all())

chaque_matin = dg.ScheduleDefinition(
    job=pipeline_complet, cron_schedule="0 6 * * *", execution_timezone="Europe/Brussels"
)

defs = dg.Definitions(
    assets=[*WS1_ASSETS, *WS5_ASSETS, *WS6_ASSETS],
    asset_checks=[*WS1_CHECKS, *WS5_CHECKS, *WS6_CHECKS],
    jobs=[pipeline_complet, nettoyage_quotidien, ws5_customer_pipeline, ws6_produits_ensemble],
    schedules=[chaque_matin],
)
