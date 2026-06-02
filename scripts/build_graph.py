"""
build_graph.py — Build GerryChain dual graphs from the Census 2020 VTD shapefile.

Produces three graphs (congress / senate / house) where every node is a
Census VTD with GEOID20 as its identifier — matching Supabase, ALARM, and
all FDP data.  Replaces the old precinct-based graphs.

Node attributes on every graph
-------------------------------
  GEOID20     11-char Census VTD identifier (e.g. '13001000001')
  TOTPOP      Total population (P0010001)
  VAP_MOD     VAP minus correctional pop (P0040001 - P0050003)
  COUNTYFP20  5-char county FIPS (for county-aware proposals)
  HDIST       Enacted 2023 State House district (1-180)
  SDIST       Enacted 2023 State Senate district (1-56)
  CDIST       Enacted 2023 Congressional district (1-14)

Usage (from fdga-chain/):
    uv run python scripts/build_graph.py                 # build all three
    uv run python scripts/build_graph.py --chamber congress
    uv run python scripts/build_graph.py --chamber house
    uv run python scripts/build_graph.py --chamber senate

After building, upload to Modal:
    python scripts/upload_to_modal.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from gerrychain import Graph

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CHAIN_ROOT = SCRIPT_DIR.parent
DATA_RAW   = CHAIN_ROOT / "data" / "raw"
DATA_GRAPH = CHAIN_ROOT / "data" / "graphs"

# Search locations for the Census VTD shapefile (largest to most specific)
VTD_CANDIDATES = [
    DATA_RAW / "ga_pl2020_vtd.zip",
    CHAIN_ROOT.parent / "fdensemble" / "input_data" / "ga_pl2020_vtd.zip",
    CHAIN_ROOT.parent / "input_datasets" / "ga_pl2020_vtd.zip",
    DATA_RAW / "ga_pl2020_vtd.shp",
]

# Enacted district shapefiles and their district column
ENACTED = {
    "house":    (DATA_RAW / "House-2023 shape.shp",        "HDIST"),
    "senate":   (DATA_RAW / "Senate-2023 shape file.shp",  "SDIST"),
    "congress": (DATA_RAW / "Congress-2023 shape.shp",     "CDIST"),
}

# VTD columns to keep (everything else is dropped before graph build)
VTD_KEEP = [
    "GEOID20",      # 11-char Census VTD ID
    "COUNTYFP20",   # county FIPS
    "TOTPOP",       # renamed from P0010001
    "VAP_MOD",      # computed: P0040001 - P0050003
    "geometry",
]


# ---------------------------------------------------------------------------
# Step 1 — Load and slim the VTD shapefile
# ---------------------------------------------------------------------------

def load_vtd(vtd_path: Path) -> gpd.GeoDataFrame:
    print(f"Loading VTD shapefile: {vtd_path.name}")
    path_str = f"zip://{vtd_path}" if vtd_path.suffix == ".zip" else str(vtd_path)
    gdf = gpd.read_file(path_str)
    print(f"  {len(gdf):,} VTDs  |  CRS: {gdf.crs}")

    if "GEOID20" not in gdf.columns:
        raise ValueError("VTD shapefile missing GEOID20 column")

    gdf["GEOID20"]    = gdf["GEOID20"].astype(str)
    gdf["COUNTYFP20"] = gdf["COUNTYFP20"].astype(str).str.zfill(3)

    # Population
    if "P0010001" in gdf.columns:
        gdf["TOTPOP"] = gdf["P0010001"].astype(int)
    elif "TOTPOP" in gdf.columns:
        gdf["TOTPOP"] = gdf["TOTPOP"].astype(int)
    else:
        raise ValueError("No population column found (expected P0010001 or TOTPOP)")

    # VAP_MOD = total VAP minus correctional facility population
    if "P0040001" in gdf.columns and "P0050003" in gdf.columns:
        gdf["VAP_MOD"] = (gdf["P0040001"] - gdf["P0050003"]).clip(lower=0).astype(int)
    else:
        print("  WARNING: P0040001/P0050003 not found — VAP_MOD set to 0")
        gdf["VAP_MOD"] = 0

    # Reproject to EPSG:4326 for consistent spatial joins
    if gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    print(f"  Total pop: {gdf['TOTPOP'].sum():,}")
    print(f"  GEOID20 sample: {gdf['GEOID20'].iloc[0]}")
    return gdf[VTD_KEEP].copy()


# ---------------------------------------------------------------------------
# Step 2 — Spatial join enacted districts onto VTDs
# ---------------------------------------------------------------------------

def join_districts(vtd_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Add HDIST, SDIST, CDIST columns to the VTD GeoDataFrame.

    Uses largest-overlap (intersection area) assignment: each VTD is assigned
    to whichever enacted district covers the greatest share of its area.

    This is correct for all chambers, including State House (180 districts)
    where districts are often smaller than a VTD and centroid-in-polygon
    produces large population deviations.
    """
    import warnings

    gdf = vtd_gdf.copy()
    # Work in a projected CRS so area calculations are meaningful
    proj_crs = "EPSG:32617"   # UTM zone 17N — covers Georgia

    gdf_proj = gdf.to_crs(proj_crs)

    for chamber, (shp_path, out_col) in ENACTED.items():
        print(f"\n  Joining {chamber} districts ({shp_path.name})…")

        if not shp_path.exists():
            print(f"    WARNING: not found — setting {out_col} = 0 for all VTDs")
            gdf[out_col] = 0
            continue

        enacted = gpd.read_file(shp_path).to_crs(proj_crs)

        # District column in enacted shapefile
        dist_src = "DISTRICT"
        if dist_src not in enacted.columns:
            alt = next((c for c in enacted.columns
                        if "dist" in c.lower() or "district" in c.lower()), None)
            if alt:
                dist_src = alt
                print(f"    Using column: {dist_src}")
            else:
                print(f"    WARNING: no district column found — setting {out_col} = 0")
                gdf[out_col] = 0
                continue

        # Largest-overlap join:
        #   1. Compute intersection polygons between each VTD and each district
        #   2. Compute area of each intersection
        #   3. Assign VTD to the district with the largest intersection area
        print(f"    Computing intersections (largest-overlap method)…")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            overlay = gpd.overlay(
                gdf_proj[["GEOID20", "geometry"]],
                enacted[["geometry", dist_src]],
                how="intersection",
                keep_geom_type=False,
            )

        overlay["_area"] = overlay.geometry.area

        # For each VTD, pick the district with the largest intersection area
        best_idx = overlay.groupby("GEOID20")["_area"].idxmax()
        best     = overlay.loc[best_idx].set_index("GEOID20")
        dist_map = best[dist_src].to_dict()

        gdf[out_col] = gdf["GEOID20"].map(dist_map)

        # Convert to integer (source may be string "01", "1", etc.)
        gdf[out_col] = (
            pd.to_numeric(gdf[out_col], errors="coerce")
            .fillna(0)
            .astype(int)
        )

        n_assigned = (gdf[out_col] > 0).sum()
        n_missing  = (gdf[out_col] == 0).sum()
        print(f"    {n_assigned:,} assigned  |  {n_missing} unassigned (set to 0)")
        if n_missing > 0:
            print(f"    Unassigned GEOIDs: "
                  f"{gdf.loc[gdf[out_col]==0, 'GEOID20'].tolist()[:5]}")

    return gdf


# ---------------------------------------------------------------------------
# Step 3 — Build and save GerryChain graph
# ---------------------------------------------------------------------------

def build_and_save(
    gdf:          gpd.GeoDataFrame,
    district_col: str,
    out_path:     Path,
) -> None:
    print(f"\n  Building dual graph (rook adjacency)…")
    graph = Graph.from_geodataframe(gdf, adjacency="rook")
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    print(f"  {n_nodes:,} nodes  |  {n_edges:,} edges")

    # Connectivity check
    components = list(nx.connected_components(graph))
    if len(components) > 1:
        sizes = sorted([len(c) for c in components], reverse=True)
        print(f"  WARNING: {len(components)} components — sizes: {sizes[:5]}")
        print(f"  Largest: {sizes[0]}, smallest: {sizes[-1]}")
        print(f"  Small island VTDs may cause GerryChain errors.")
    else:
        print(f"  ✓ Fully connected")

    # Validate key attributes
    sample = graph.nodes[next(iter(graph.nodes()))]
    for attr in ["GEOID20", "TOTPOP", district_col]:
        val = sample.get(attr, "MISSING")
        print(f"  [{attr}] sample: {val}")

    n_districts = max(
        graph.nodes[n].get(district_col, 0) for n in graph.nodes()
    )
    total_pop = sum(graph.nodes[n].get("TOTPOP", 0) for n in graph.nodes())
    print(f"  Districts: {n_districts}  |  Total pop: {total_pop:,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph.to_json(str(out_path))
    size_mb = out_path.stat().st_size / 1_048_576
    print(f"  ✓ Saved: {out_path}  ({size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build GerryChain dual graphs from Census 2020 VTD shapefile.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--chamber",
        choices=["congress", "senate", "house", "all"],
        default="all",
        help="Which chamber to build (default: all three)",
    )
    parser.add_argument(
        "--vtd-file",
        type=Path,
        default=None,
        help="Path to VTD shapefile or zip (auto-detected if omitted)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_GRAPH,
        help="Output directory (default: data/graphs/)",
    )
    args = parser.parse_args()

    # Find VTD file
    vtd_path = args.vtd_file
    if vtd_path is None:
        vtd_path = next((p for p in VTD_CANDIDATES if p.exists()), None)
    if vtd_path is None or not vtd_path.exists():
        print("ERROR: Census VTD shapefile not found. Tried:")
        for p in VTD_CANDIDATES:
            print(f"  {p}")
        print("\nCopy ga_pl2020_vtd.zip to data/raw/ and try again.")
        sys.exit(1)

    # ── Step 1: load VTD base ────────────────────────────────────────────────
    vtd_gdf = load_vtd(vtd_path)

    # ── Step 2: join all district assignments ────────────────────────────────
    print("\nJoining enacted district assignments…")
    vtd_gdf = join_districts(vtd_gdf)

    # ── Step 3: build graphs ─────────────────────────────────────────────────
    chambers = (
        ["congress", "senate", "house"]
        if args.chamber == "all"
        else [args.chamber]
    )

    for chamber in chambers:
        _, out_col = ENACTED[chamber]
        out_path   = args.out_dir / f"ga_{chamber}.json"
        print(f"\n{'='*60}")
        print(f"Building ga_{chamber}.json  (district col: {out_col})")
        print(f"{'='*60}")
        build_and_save(vtd_gdf, out_col, out_path)

    print(f"\n{'='*60}")
    print("Done. Next steps:")
    print("  1. Verify:  modal run modal_app.py::list_volume")
    print("  2. Upload:  python scripts/upload_to_modal.py")
    print("  3. Test run:")
    print("       uv run python scripts/run_ensemble.py \\")
    print("           --run-name vtd_test --n-steps 100 --pop-epsilon 0.02 --modal")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
