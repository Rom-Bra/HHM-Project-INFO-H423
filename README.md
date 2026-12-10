# INFO-H423 — Happy Hours Market

Projet de Data Mining (INFO-H423, ULB) pour **Happy Hours Market (HHM)** couvrant trois workstreams complémentaires :
- **Workstream 1 — Qualité des données & disponibilité quotidienne** (`workstream1`) : nettoyage unifié des snapshots, du référentiel produits (`ref_propre.parquet` avec libellés canoniques `unifier`), des commandes pickup et des commandes clients (`clean_orders` avec flags qualité partagés).
- **Workstream 5 — Comportement client** (`workstream5`) : segmentation RFM/cadence (K-Means `k = 4` + DBSCAN), prédiction du churn (fenêtre adaptative `21–90` jours, benchmark CV & backtest de cohérence), recommandation next-purchase hybride (Random Forest + règles WS6 + alertes stock WS1) et réconciliation des points de retrait.
- **Workstream 6 — Produits achetés ensemble** (`workstream6`) : règles d'association par paires à 3 niveaux de taxonomie (`produit`, `concept`, `categorie`), analyse de sensibilité aux lignes suspectes et stabilité temporelle.

## Structure du dépôt

- `src/pipeline/` : pipeline unifié Dagster et modules métiers réutilisables :
  - `paths.py` : résolution automatique des dossiers (`Data/Raw` ou `Data/Project Data-20261203` → `Data/Cleaned data`)
  - `ws1/` & `ws1_assets.py` : modules WS1 organisés par domaine (`normalization.py`, `snapshots.py`, `reference.py`, `orders.py`, `validation.py`)
  - `ws5/` & `ws5_assets.py` : modules WS5 organisés par étape (`cleaning.py`, `features.py`, `segmentation.py`, `churn.py`, `next_purchase.py`, `reporting.py`)
  - `ws6/` & `ws6_assets.py` : modules WS6 organisés par étape (`baskets.py`, `mining.py`, `validation.py`)
  - `definitions.py` : point d'entrée unifié Dagster (WS1 + WS5 + WS6, 28 assets)
- `src/dashboard/` : dashboard Streamlit multi-onglets (`app.py`, `ws1.py`, `ws5.py`, `ws6.py`)
- `Notebooks/` : notebooks d'analyse (`Workstream1-Availability_propre.ipynb`, `Workstream5-CustomerBehaviour.ipynb`, `Workstream6-Produits_achetes_ensemble.ipynb`)
- `Data/` *(ignoré par Git)* : `Raw/` (ou `Project Data-20261203/`) et `Cleaned data/`

## Commandes de lancement (depuis la racine du projet)

1. **Matérialiser le pipeline Dagster (WS1 + WS5 + WS6) :**
   ```bash
   dagster dev -m src.pipeline.definitions
   ```
   Ouvrir http://localhost:3000 et cliquer sur **Materialize all** (ou exécuter le job `pipeline_complet`).

2. **Lancer le dashboard Streamlit :**
   ```bash
   streamlit run src/dashboard/app.py
   ```
