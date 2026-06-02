# Archive — Superseded Scripts

These scripts are kept for historical reference but are no longer part of the active pipeline.

| Script | Why archived |
|---|---|
| `compute_metrics.py` | Computed metrics from old-style `elections.json`. Replaced by `fdp/scripts/score_ensemble_plans.py` + Supabase pipeline. |
| `export_static.py` | Pre-computed static JSON for GitHub Pages API-less mode. Replaced by Modal serverless deployment. |
| `fetch_elections.py` | Downloaded election results from OpenElections. Replaced by the block→VTD aggregation pipeline (`fdp/scripts/build_vtd_inputs.py`). |
| `fetch_precinct_data.py` | Download guide for MGGG precinct shapefiles. Replaced by direct Census 2020 VTD shapefile usage. |
| `prep_data.py` | Column normalisation for old MGGG precinct shapefile format. Replaced by direct Census VTD usage. |
