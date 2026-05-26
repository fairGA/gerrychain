# fdga-chain — Ensemble Redistricting Analysis

GerryChain-powered redistricting ensemble analysis API.
Part of the [Fair Districts GA](https://fairdistrictsga.org) toolset.

---

## Purpose

fdga-chain generates thousands of algorithmically-drawn "neutral" redistricting
maps that satisfy all legal constraints (equal population, contiguous districts),
then compares Georgia's enacted maps against this statistical baseline.

The key insight: if the enacted map is an extreme outlier among 10,000 randomly
generated fair maps, that's evidence of intentional partisan manipulation — not
just a side-effect of geography.

**Audience:** Researchers, expert witnesses, data-savvy advocates; also powers
any frontend that needs ensemble statistics.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| API | FastAPI + uvicorn |
| Redistricting | GerryChain 0.3.2 (ReCom algorithm) |
| Geospatial | GeoPandas 1.1, Fiona 1.10, Shapely 2.1, PyProj 3.7 |
| Data | Pandas 3.0, PyArrow 23 |
| Package manager | uv |
| Deployment | Modal (serverless containers with persistent volume) |
| Data platform | fdp (local path dependency) |

---

## Directory Layout

```
fdga-chain/
├── api/
│   ├── main.py           ← FastAPI app — all HTTP endpoints
│   └── data_loader.py    ← State-aware data loading with in-memory cache
├── data/
│   ├── states/
│   │   └── GA/
│   │       ├── config.json             ← State metadata, redistricting cycles
│   │       ├── congress/
│   │       │   └── {year}/boundaries.geojson
│   │       ├── house/ ...
│   │       └── senate/ ...
│   ├── graphs/                         ← GerryChain dual-graph JSON (adjacency)
│   │   ├── ga_congress.json
│   │   ├── ga_house.json
│   │   └── ga_senate.json
│   ├── ensembles/                      ← ReCom algorithm output
│   │   ├── {chamber}_ensemble.parquet  ← One row per map, one col per metric
│   │   ├── {chamber}_meta.json         ← Run metadata (steps, epsilon, runtime)
│   │   └── {chamber}_stability.json    ← Per-precinct stability scores
│   └── raw/                            ← Precinct shapefiles + enacted shapefiles
├── scripts/
│   ├── fetch_precinct_data.py  ← Instructions for downloading MGGG shapefile
│   ├── prep_data.py            ← Standardise column names across MGGG variants
│   ├── build_graph.py          ← Shapefile → GerryChain dual-graph JSON
│   ├── run_ensemble.py         ← Run ReCom and save parquet output
│   ├── compute_metrics.py      ← Calculate per-plan metrics from ensemble
│   ├── fetch_boundaries.py     ← Download/convert enacted boundaries
│   ├── fetch_elections.py      ← Fetch election results
│   └── upload_to_modal.py      ← Upload data volume to Modal
├── modal_app.py                ← Modal deployment configuration
├── pyproject.toml              ← Dependencies including fdp path dep
└── .env.example
```

---

## Setup

```bash
cd ~/codebox/fdga-chain
uv sync
cp .env.example .env
```

`.env` values:

```env
MAPBOX_TOKEN=pk.eyJ1...          # Served to frontend via GET /api/config
LLM_PROVIDER=ollama/llama3.2:3b  # For narrative generation (optional)
OLLAMA_BASE_URL=http://localhost:11434
GROQ_API_KEY=                    # Groq fallback for LLM
LRDB_DATA_PATH=../lrdb/public/assets/lrdb_web_20260216.geojson
DEFAULT_STEPS=10000
DEFAULT_EPSILON=0.05
FDP_ROOT=../fdp                  # Path to Fair Districts Data Platform
```

---

## Workflow

### First-time data setup

```bash
# 1. Download MGGG precinct shapefile (follow instructions in script)
uv run python scripts/fetch_precinct_data.py

# 2. Standardise column names
uv run python scripts/prep_data.py

# 3. Build GerryChain dual graphs (one per chamber, ~5 min each)
uv run python scripts/build_graph.py --chamber congress
uv run python scripts/build_graph.py --chamber house
uv run python scripts/build_graph.py --chamber senate
```

### Run an ensemble (offline, computationally intensive)

```bash
# Takes 30–90 minutes per chamber on a laptop
uv run python scripts/run_ensemble.py --chamber house --steps 10000
uv run python scripts/run_ensemble.py --chamber senate --steps 10000
uv run python scripts/run_ensemble.py --chamber congress --steps 10000
```

Outputs: `data/ensembles/{chamber}_ensemble.parquet` (~100–250 KB each)

### Start the API server

```bash
uv run uvicorn api.main:app --reload --port 8001
# → http://localhost:8001/docs  (interactive Swagger UI)
```

---

## API Reference

### State-aware endpoints (v2)

| Endpoint | Description |
|---|---|
| `GET /api/states` | List states with available data |
| `GET /api/states/{state}/info` | State metadata, chambers, cycle years |
| `GET /api/states/{state}/{chamber}/cycles` | Available redistricting cycles |
| `GET /api/states/{state}/{chamber}/boundaries/{year}` | Enacted GeoJSON for a cycle |
| `GET /api/states/{state}/{chamber}/metrics/{year}` | Efficiency gap + wasted votes per cycle |
| `GET /api/states/{state}/{chamber}/ensemble/summary` | Full metric distribution stats |
| `GET /api/states/{state}/{chamber}/ensemble/histogram?metric=dem_seats` | Histogram data |
| `GET /api/states/{state}/{chamber}/ensemble/enacted` | Enacted plan vs. ensemble comparison |
| `GET /api/maps/{state}/{chamber}/enacted` | Most recent enacted GeoJSON |
| `GET /api/maps/{state}/{chamber}/stability` | Precinct stability heatmap GeoJSON |
| `POST /api/states/{state}/{chamber}/ensemble/run` | Trigger async GerryChain run |
| `GET /api/ensemble/runs` | Status of all ensemble runs |

### Legacy GA shortcuts (backward-compatible)

`/api/chambers`, `/api/ensemble/{chamber}/summary`, `/api/ensemble/{chamber}/histogram`,
`/api/ensemble/{chamber}/enacted`, `/api/maps/{chamber}/enacted`,
`/api/maps/{chamber}/stability`

### Utility

| Endpoint | Description |
|---|---|
| `GET /api/config` | Mapbox token + feature flags for frontends |
| `GET /api/lrdb/jurisdiction/{name}` | Look up a jurisdiction in LRDB |
| `GET /health` | Liveness check |

---

## Key Metrics

| Metric | Meaning | Significance threshold |
|---|---|---|
| `dem_seats` | Democratic seat count in the plan | Compare to ensemble median |
| `efficiency_gap` | Wasted-vote asymmetry between parties | >±5% = significant partisan bias |
| `mean_median` | Mean minus median Democratic vote share | >±2% = potential bias |
| `polsby_popper_mean` | Average district compactness (0–1) | <0.15 = potentially irregular |
| `majority_minority_districts` | Districts where minority VAP ≥ 50% | Compare to VRA requirements |
| `num_cut_edges` | Map fragmentation proxy | Higher = more split communities |

### What the enacted comparison looks like

`GET /api/states/GA/house/ensemble/enacted` returns per metric:

```json
{
  "dem_seats": {
    "enacted_value": 65,
    "ensemble_median": 72.3,
    "percentile_rank": 4.2,
    "is_outlier": true,
    "interpretation": "Democrats win 7.3 fewer seats than the median neutral map. Only 4.2% of the 10,000 randomly drawn fair maps produced fewer Democratic seats."
  }
}
```

This format is designed to be shown directly to non-technical audiences.

---

## Data Architecture

### Precinct shapefile → dual graph → ensemble

```
MGGG shapefile (ga_gen_20_{chamber}_prec.shp)
    │
    ▼ scripts/prep_data.py (column normalisation)
    │
    ▼ scripts/build_graph.py
    │
data/graphs/ga_{chamber}.json   ← adjacency list, node attrs: pop, VAP, votes
    │
    ▼ scripts/run_ensemble.py (GerryChain ReCom)
    │
data/ensembles/{chamber}_ensemble.parquet   ← 10,000 maps × N metrics
data/ensembles/{chamber}_stability.json     ← per-precinct stability scores
```

### Column normalisation

`prep_data.py` (and `PrecinctLoader` in fdp) normalises MGGG column names
so downstream code is stable across shapefile releases:

| Canonical | MGGG aliases |
|---|---|
| `TOTPOP` | `TOTPOP20` |
| `BVAP` | `BVAP20` |
| `DEM_VOTES` | `G20PREDBID`, `G16PREDCLI`, `PRES_DEM` |
| `REP_VOTES` | `G20PRERTRU`, `G16PRERTRU`, `PRES_REP` |
| `CDIST` / `HDIST` / `SDIST` | `CD`, `HD`, `SD` |

---

## FDP Integration

fdga-chain imports `fdp` as a Python path dependency:

```toml
# pyproject.toml
[tool.uv.sources]
fdp = { path = "../fdp", editable = true }
```

`api/data_loader.py` tries fdp first, falls back to the local `data/` layout:

```python
from fdp import DataPlatform
platform = DataPlatform(app="fdga_chain")
# Resolves through workspace → main repo fallback
path = platform.resolve("ensembles/house_ensemble.parquet")
```

To test with a private workspace (e.g. new precinct file):

```bash
fdp workspace create new_precincts --base main
cp ~/new_precinct.shp ~/codebox/fgdp/fdp/data/workspaces/new_precincts/precincts/
FDP_WORKSPACE=new_precincts uv run uvicorn api.main:app --reload --port 8001
```

---

## Modal Deployment

Modal hosts the API as a serverless container with a persistent volume for data.

```bash
# One-time setup
pip install modal && modal setup
modal secret create fdga-chain-secrets MAPBOX_TOKEN=pk.eyJ1...

# Upload data to Modal volume
uv run python scripts/upload_to_modal.py

# Deploy
modal deploy modal_app.py
```

**Container image (baked at build time):** `api/`, `pyproject.toml`

**Persistent volume (uploaded separately):**
`data/ensembles/`, `data/states/`, `data/raw/` (~50 MB), `data/graphs/`

**NOT uploaded** (only needed for local GerryChain runs):
`data/raw/ga_pl2020_*.shp` (Census block-level, ~3 GB)

After deploying, update any frontend that calls this API with the new Modal URL.

---

## Related Projects

| Project | Integration |
|---|---|
| **fdp** | Python package dep; resolves data paths workspace-aware |
| **lrdb** | Reads `lrdb_web_20260216.geojson` via `LRDB_DATA_PATH` env var (migrating to fdp) |
| **fdex** | Shares boundary GeoJSON via fdp |
| **map-compare** | Can consume `/ensemble/enacted` endpoint for plan scoring |
