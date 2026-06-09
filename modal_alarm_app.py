"""
modal_alarm_app.py — ALARM/redist SMC ensemble compute on Modal.

Mirrors modal_app.py (GerryChain) but runs R instead of Python.
The base image is rocker/geospatial (R 4.x + spatial libs pre-installed)
with redist + arrow + jsonlite installed on top.

─── Usage ────────────────────────────────────────────────────────────────────

  One-time setup:
    1. pip install modal
    2. modal setup
    3. modal deploy modal_alarm_app.py

  Upload the ALARM map RDS to the volume (one-time):
    modal volume put fdga-chain-data \\
        fdensemble/dataverse_files/GA_cd_2020/GA_cd_2020_map.rds \\
        /alarm/GA_cd_2020_map.rds

  Run an ensemble (blocking — waits for result):
    uv run python scripts/run_alarm_ensemble.py \\
        --run-name congress_alarm_v1 \\
        --modal

  Run async (fire-and-forget):
    uv run python scripts/run_alarm_ensemble.py \\
        --run-name congress_alarm_v1 \\
        --modal-async

  Check volume contents:
    modal run modal_alarm_app.py::list_volume

─── Volume layout ────────────────────────────────────────────────────────────

  Persistent volume "fdga-chain-data" (shared with GerryChain app):

    /alarm/           — congress ALARM map RDS (GA_cd_2020_map.rds)
    /maps/            — other chamber ALARM map RDS files:
                          GA_ss_2020_map.rds   — State Senate 56-district map
    /ensemble/        — plan parquets written by this app

─── Image notes ─────────────────────────────────────────────────────────────

  Base: modal.Image.debian_slim (Python pre-installed — required by Modal)
    apt packages: r-base, r-base-dev, GDAL/GEOS/PROJ/udunits2 dev libs

  R packages installed at image build time:
    sf        — spatial features (GDAL/GEOS/PROJ binding)
    redist    — ALARM SMC + ReCom sampler (Harvard/MGGG)
    arrow     — Parquet I/O
    jsonlite  — JSON serialization

  Build time: ~20-30 min on first deploy (redist bundles + compiles GEOS).
  After first build the image is cached by Modal.

  Why not rocker/geospatial? Modal requires a detectable Python installation
  in the image. rocker/* images have no Python, causing a deploy-time error.

"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Persistent volume (shared with GerryChain modal_app.py)
# ---------------------------------------------------------------------------

data_volume = modal.Volume.from_name("fdga-chain-data", create_if_missing=True)

# ---------------------------------------------------------------------------
# R image — rocker/geospatial + redist + arrow
# ---------------------------------------------------------------------------

alarm_image = (
    # debian_slim gives Modal a detectable Python — rocker/* images have no Python.
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        # R runtime + compiler
        "r-base",
        "r-base-dev",
        # Geospatial system libs required by the sf R package (redist dependency)
        "libgdal-dev",
        "libgeos-dev",
        "libproj-dev",
        "libudunits2-dev",
        # Other R package build deps
        "libcurl4-openssl-dev",
        "libssl-dev",
        "libxml2-dev",
        "libfontconfig1-dev",
        "cmake",
        "make",
        "g++",
    )
    .run_commands(
        # Install sf first so redist picks up the system GEOS/GDAL
        "R -e \"install.packages('sf',       repos='https://cloud.r-project.org', dependencies=TRUE)\"",
        "R -e \"install.packages('redist',   repos='https://cloud.r-project.org', dependencies=TRUE)\"",
        "R -e \"install.packages('arrow',    repos='https://cloud.r-project.org', dependencies=TRUE)\"",
        "R -e \"install.packages('jsonlite', repos='https://cloud.r-project.org', dependencies=TRUE)\"",
    )
    # Bake the R runner script into the image
    .add_local_file(
        Path(__file__).parent / "scripts" / "run_alarm_ensemble.R",
        "/app/run_alarm_ensemble.R",
    )
)

# ---------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------

app = modal.App("fdga-alarm")

# ---------------------------------------------------------------------------
# Single SMC chain (on-demand, scaled to 4 CPU / 16 GB)
# ---------------------------------------------------------------------------

@app.function(
    image       = alarm_image,
    volumes     = {"/data": data_volume},
    cpu         = 4,
    memory      = 16384,         # 16 GB — redist SMC can be memory-intensive
    timeout     = 3600 * 4,      # 4-hour limit per chain
    retries     = 0,             # no automatic retry; orchestrator handles failures
)
def run_alarm_chain_modal(
    run_name: str,
    chain_idx: int,
    draw_offset: int,
    nsims: int,
    pop_tol: float,
    compactness: float,
    seed: int,
    chamber: str,
    n_districts: int,
    counties_col: str,
    map_rds_path: str = "/data/alarm/GA_cd_2020_map.rds",
) -> dict:
    """
    Run a single redist SMC chain inside a Modal container.
    Returns a summary dict with the output parquet path and timing.
    """
    import subprocess
    import time

    r_script   = "/app/run_alarm_ensemble.R"
    output_dir = "/data/ensemble"
    output_path = f"{output_dir}/{run_name}_chain{chain_idx}_plans.parquet"

    import os
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "Rscript", "--vanilla", r_script,
        map_rds_path,
        output_path,
        str(chain_idx),
        str(draw_offset),
        str(nsims),
        str(pop_tol),
        str(compactness),
        str(seed),
        run_name,
        chamber,
        str(n_districts),
        counties_col,
    ]

    print(f"[Modal chain {chain_idx}] Starting Rscript…")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=False, text=True)
    elapsed = time.time() - t0

    if result.returncode != 0:
        raise RuntimeError(f"Rscript chain {chain_idx} failed (exit {result.returncode})")

    # Commit so the parquet is visible to the orchestrator
    data_volume.commit()

    return {
        "chain_idx":   chain_idx,
        "output_path": output_path,
        "elapsed_sec": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Orchestrator — parallelizes chains, concatenates results
# ---------------------------------------------------------------------------

@app.function(
    image   = alarm_image,
    volumes = {"/data": data_volume},
    cpu     = 2,
    memory  = 8192,
    timeout = 3600 * 5,   # outer timeout; chains run in parallel
)
def run_alarm_ensemble_on_modal(run_name: str, params: dict) -> dict:
    """
    Orchestrate multiple parallel SMC chains on Modal.

    Called by run_alarm_ensemble.py --modal.
    Returns a summary dict consumed by the CLI to print next steps.
    """
    import json
    import os
    import time

    import pyarrow as pa
    import pyarrow.parquet as pq

    smc          = params.get("mcmc", {})
    nsims        = int(smc.get("nsims",        5000))
    n_chains     = int(smc.get("n_chains",     2))
    pop_tol      = float(smc.get("pop_epsilon", 0.01))
    compactness  = float(smc.get("compactness", 1.0))
    seed         = int(smc.get("random_seed",   42) or 0)
    counties_col = str(smc.get("counties_col",  "pseudo_county"))
    chamber      = params.get("chamber", {}).get("name", "congress")
    n_districts  = int(params.get("chamber", {}).get("n_districts", 14))
    district_col = params.get("chamber", {}).get("district_col", "cd_2020")
    # map_rds_path can be overridden per run; defaults to congress map for
    # backward compatibility. Senate runs should pass:
    #   params["map_rds_path"] = "/data/maps/GA_ss_2020_map.rds"
    map_rds_path = params.get("map_rds_path", "/data/alarm/GA_cd_2020_map.rds")

    if not os.path.exists(map_rds_path):
        _UPLOAD_HINTS = {
            "/data/alarm/GA_cd_2020_map.rds": (
                "modal volume put fdga-chain-data \\\n"
                "    fdensemble/dataverse_files/GA_cd_2020/GA_cd_2020_map.rds \\\n"
                "    /alarm/GA_cd_2020_map.rds"
            ),
            "/data/maps/GA_ss_2020_map.rds": (
                "Rscript fdp/scripts/build_senate_map.R  # build locally first\n"
                "modal volume put fdga-chain-data \\\n"
                "    fdensemble/dataverse_files/GA_ss_2020/GA_ss_2020_map.rds \\\n"
                "    /maps/GA_ss_2020_map.rds"
            ),
        }
        hint = _UPLOAD_HINTS.get(map_rds_path, f"upload {map_rds_path} to the volume")
        raise FileNotFoundError(
            f"Map RDS not found at {map_rds_path}.\n"
            f"Upload it first:\n  {hint}"
        )

    print(f"[ALARM orchestrator] run_name={run_name}")
    print(f"  {n_chains} chains × {nsims:,} plans = {n_chains * nsims:,} total")
    t_start = time.time()

    # ── Launch chains in parallel via .starmap() ──────────────────────────────
    chain_args = [
        (
            run_name, chain_i, (chain_i - 1) * nsims,
            nsims, pop_tol, compactness, seed,
            chamber, n_districts, counties_col, map_rds_path,
        )
        for chain_i in range(1, n_chains + 1)
    ]

    chain_results = list(
        run_alarm_chain_modal.starmap(chain_args)
    )

    print(f"[ALARM orchestrator] All {n_chains} chains complete.")

    # ── Prepend enacted plan (extracted from map RDS via R) ───────────────────
    print(f"[ALARM orchestrator] Extracting enacted plan (col={district_col})…")
    r_code = f"""
map <- readRDS("{map_rds_path}")
geoids <- as.character(map$GEOID)
dists  <- as.integer(map${district_col})
cat(paste(paste(geoids, dists, sep=","), collapse="\\n"), "\\n")
"""
    with open("/tmp/extract_enacted.R", "w") as f:
        f.write(r_code)

    import subprocess
    res = subprocess.run(
        ["Rscript", "--vanilla", "/tmp/extract_enacted.R"],
        capture_output=True, text=True, timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Enacted extraction failed:\n{res.stderr}")

    rows = [r.strip().split(",") for r in res.stdout.strip().splitlines() if r.strip()]
    geoids_enacted    = [r[0] for r in rows]
    districts_enacted = [int(r[1]) for r in rows]
    n_vtds = len(geoids_enacted)

    enacted_table = pa.table({
        "plan_id":   pa.array([run_name] * n_vtds, type=pa.string()),
        "draw":      pa.array([0]        * n_vtds, type=pa.int32()),
        "geoid":     pa.array(geoids_enacted,      type=pa.string()),
        "district":  pa.array(districts_enacted,   type=pa.int32()),
        "geo_level": pa.array(["vtd"] * n_vtds,   type=pa.string()),
        "state":     pa.array(["GA"]  * n_vtds,   type=pa.string()),
        "chamber":   pa.array([chamber] * n_vtds,  type=pa.string()),
    })

    # ── Concatenate: enacted + all chains ─────────────────────────────────────
    tables = [enacted_table]
    for cr in chain_results:
        tables.append(pq.read_table(cr["output_path"]))

    final_table = pa.concat_tables(tables)
    final_path  = f"/data/ensemble/{run_name}_plans.parquet"

    pq.write_table(final_table, final_path, compression="zstd")

    # Clean up per-chain temp files
    for cr in chain_results:
        try:
            os.unlink(cr["output_path"])
        except OSError:
            pass

    data_volume.commit()

    runtime   = time.time() - t_start
    size_mb   = os.path.getsize(final_path) / 1_048_576
    n_draws   = n_chains * nsims + 1   # +1 for enacted

    # Write meta JSON alongside the parquet
    meta = {
        "run_name":        run_name,
        "benchmark_id":    params.get("benchmark_id"),
        "algorithm":       "smc",
        "n_chains":        n_chains,
        "nsims_per_chain": nsims,
        "n_draws":         n_draws,
        "n_vtds":          n_vtds,
        "pop_tol":         pop_tol,
        "compactness":     compactness,
        "seed":            seed,
        "runtime_seconds": round(runtime, 1),
        "plans_file":      final_path,
        "size_mb":         round(size_mb, 2),
    }
    with open(f"/data/ensemble/{run_name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    data_volume.commit()

    return {
        "status":          "completed",
        "n_draws":         n_draws,
        "runtime_minutes": round(runtime / 60, 1),
        "plans_file":      final_path,
        "size_mb":         round(size_mb, 2),
    }


# ---------------------------------------------------------------------------
# Utility — inspect volume contents
# ---------------------------------------------------------------------------

@app.function(
    image   = alarm_image,
    volumes = {"/data": data_volume},
)
def list_volume() -> None:
    """Print the contents of the fdga-chain-data volume under /alarm, /maps, and /ensemble."""
    import os
    for subdir in ["/data/alarm", "/data/maps", "/data/ensemble"]:
        print(f"\n{subdir}/")
        if not os.path.exists(subdir):
            print("  (empty)")
            continue
        for fname in sorted(os.listdir(subdir)):
            fpath = os.path.join(subdir, fname)
            size  = os.path.getsize(fpath) / 1_048_576
            print(f"  {fname}  ({size:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI entrypoint — run an ALARM SMC ensemble for any chamber
#
# Usage examples:
#
#   Senate (default):
#     modal run modal_alarm_app.py::run_alarm_smc \
#         --run-name senate_alarm_v1
#
#   Congress (override defaults):
#     modal run modal_alarm_app.py::run_alarm_smc \
#         --run-name congress_alarm_v2 \
#         --chamber congress --n-districts 14 --district-col cd_2020 \
#         --pop-tol 0.01 \
#         --map-rds-path /data/alarm/GA_cd_2020_map.rds
#
#   Quick test (100 plans, 1 chain):
#     modal run modal_alarm_app.py::run_alarm_smc \
#         --run-name senate_test --nsims 100 --n-chains 1
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def run_alarm_smc(
    run_name:     str,
    chamber:      str   = "senate",
    n_districts:  int   = 56,
    district_col: str   = "SDIST",
    nsims:        int   = 10000,
    n_chains:     int   = 5,
    pop_tol:      float = 0.05,
    compactness:  float = 1.0,
    seed:         int   = 42,
    counties_col: str   = "pseudo_county",
    map_rds_path: str   = "/data/maps/GA_ss_2020_map.rds",
) -> None:
    """
    Dispatch an ALARM redist SMC ensemble to Modal (blocking).

    Assembles a params dict matching the BenchmarkConfig structure and calls
    run_alarm_ensemble_on_modal.  Use --map-rds-path to point at a different
    chamber's RDS already uploaded to the volume.
    """
    params = {
        "benchmark_id": run_name,
        "chamber": {
            "name":         chamber,
            "n_districts":  n_districts,
            "district_col": district_col,
        },
        "mcmc": {
            "algorithm":    "smc",
            "nsims":        nsims,
            "n_chains":     n_chains,
            "pop_epsilon":  pop_tol,
            "compactness":  compactness,
            "random_seed":  seed,
            "counties_col": counties_col,
        },
        "map_rds_path": map_rds_path,
    }

    total_plans = nsims * n_chains
    print(f"\n{'='*60}")
    print(f"ALARM SMC  →  Modal (blocking)")
    print(f"  run_name    : {run_name}")
    print(f"  chamber     : {chamber}  ({n_districts} districts)")
    print(f"  nsims       : {nsims:,} × {n_chains} chains = {total_plans:,} plans")
    print(f"  pop_tol     : ±{pop_tol*100:.1f}%")
    print(f"  compactness : {compactness}")
    print(f"  seed        : {seed}")
    print(f"  map_rds     : {map_rds_path}")
    print(f"{'='*60}\n")
    print("Waiting for Modal run to complete…  (Ctrl-C to detach)\n")

    try:
        result = run_alarm_ensemble_on_modal.remote(run_name, params)
    except KeyboardInterrupt:
        print("\nDetached (run continues on Modal).")
        print(f"  Check: modal run modal_alarm_app.py::list_volume")
        return

    print(f"\n{'='*60}")
    print(f"COMPLETE: {run_name}")
    print(f"  n_draws  : {result.get('n_draws'):,}")
    print(f"  runtime  : {result.get('runtime_minutes')} min")
    print(f"  plans    : {result.get('plans_file')}")
    print(f"  size     : {result.get('size_mb')} MB")
    print(f"{'='*60}")
    print(f"\nDownload plans:")
    print(f"  modal volume get fdga-chain-data /ensemble/{run_name}_plans.parquet .")
    print(f"\nScore plans:")
    print(f"  uv run python fdp/scripts/score_ensemble_plans.py \\")
    print(f"      --run-name {run_name} \\")
    print(f"      --config fdp/configs/benchmarks/ga_{chamber}_2026_alarm.yml")
