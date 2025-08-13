# src/nfl_rb_room/pipeline.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List
from datetime import date

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

import nfl_data_py as nfl

import logging
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

# ---------- Helpers ----------------------------------------------------

def _age_on(birthdate, on_date):
    """Return float age in years at on_date, or None if unknown."""
    if birthdate is None or pd.isna(birthdate):
        return None
    try:
        bd = pd.to_datetime(birthdate).date()
    except Exception:
        return None
    rd = relativedelta(on_date, bd)
    return rd.years + rd.months / 12.0

def _norm_team_code(x: str) -> str:
    if x is None:
        return x
    x = str(x).strip().upper()
    mapping = {
        "JAX": "JAC",
        "WSH": "WAS",
        "ARZ": "ARI",
        "SD":  "LAC",
        "STL": "LAR",
        "OAK": "LV",
        "LA":  "LAR",  # sometimes scraped w/out suffix
    }
    return mapping.get(x, x)

# ---------- Imports from local modules --------------------------------

from .data_sources import (
    load_depth_chart_rb_room,
    load_weekly_offense,
    load_snap_counts,
    load_rosters,
    load_draft_picks,           # kept for future extensions (not used directly here)
    load_unit_grades_with_fallback,
)
from .metrics import compute_player_game_metrics, summarize_player_season

# ---------- Options ----------------------------------------------------

@dataclass
class BuildOptions:
    season: int = 2025
    prev_season: int = 2024
    depth_chart_week: Optional[int] = None
    restrict_teams: Optional[List[str]] = None
    unit_grades_override_csv: Optional[str] = None

# --- schema normalizer for roster frames ---
def _normalize_rosters(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # player_name
    if "player_name" not in df.columns:
        if "football_name" in df.columns:
            df["player_name"] = df["football_name"]
        elif {"first_name","last_name"}.issubset(df.columns):
            df["player_name"] = (df["first_name"].fillna("") + " " + df["last_name"].fillna("")).str.strip()

    # position
    if "position" not in df.columns:
        for alt in ("depth_chart_position", "ngs_position", "pos"):
            if alt in df.columns:
                df["position"] = df[alt]
                break

    # college_name
    if "college_name" not in df.columns:
        if "college" in df.columns:
            df["college_name"] = df["college"]
        else:
            df["college_name"] = pd.NA

    # birthdate
    if "birthdate" not in df.columns and "birth_date" in df.columns:
        df["birthdate"] = df["birth_date"]

    # ids commonly renamed
    if "gsis_id" not in df.columns and "gsis_it_id" in df.columns:
        df["gsis_id"] = df["gsis_it_id"]

    return df

def _flex_find(df: pd.DataFrame, *names: str) -> Optional[str]:
    """Return the first matching column name (case-insensitive) or None."""
    lookup = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lookup:
            return lookup[n.lower()]
    return None

def _pick_previous_team(snap_counts_prev: pd.DataFrame) -> pd.DataFrame:
    """
    From prior-season snap counts, pick the team with the highest total offense snaps
    for each player. Returns either:
      - ["player_id","previous_team"]  (preferred), or
      - ["player","previous_team"]     (name fallback)
    """
    team_col = _flex_find(snap_counts_prev, "recent_team", "team", "team_abbr")
    pid_col  = _flex_find(snap_counts_prev, "player_id", "gsis_id", "nfl_player_id")
    name_col = _flex_find(snap_counts_prev, "player", "player_name", "player_display_name")
    snap_col = _flex_find(snap_counts_prev, "offense_snaps", "offense", "off_snaps", "o_snaps")

    if not team_col:
        raise RuntimeError("snap counts missing team column")

    df = snap_counts_prev.copy()
    if snap_col is None:
        # Some sources don’t split offense/defense snaps. Use a proxy so we can still pick a team.
        df["__snap_proxy__"] = 1.0
        snap_col = "__snap_proxy__"

    if pid_col:
        df = df.rename(columns={pid_col: "player_id", team_col: "team"})
        grp = df.groupby(["player_id", "team"], as_index=False)[snap_col].sum()
        top = grp.sort_values(["player_id", snap_col], ascending=[True, False]).drop_duplicates("player_id")
        return top.rename(columns={"team": "previous_team"})[["player_id", "previous_team"]]

    if name_col:
        df = df.rename(columns={name_col: "player", team_col: "team"})
        grp = df.groupby(["player", "team"], as_index=False)[snap_col].sum()
        top = grp.sort_values(["player", snap_col], ascending=[True, False]).drop_duplicates("player")
        return top.rename(columns={"team": "previous_team"})[["player", "previous_team"]]

    raise RuntimeError("snap counts missing player id and player name")


def _players_name_map() -> pd.DataFrame:
    """
    Build a robust [player_id, player] name map from nfl.import_players(), handling
    column name variations across library versions.
    """
    p = nfl.import_players()
    id_col = _flex_find(p, "player_id", "gsis_id", "nfl_player_id")
    nm_col = _flex_find(p, "display_name", "player_display_name", "player_name", "full_name")
    out = p.copy()
    if id_col:
        out = out.rename(columns={id_col: "player_id"})
    else:
        # No usable id column — return empty and avoid crashing.
        return pd.DataFrame(columns=["player_id", "player"])
    if nm_col:
        out = out.rename(columns={nm_col: "player"})
    else:
        out["player"] = pd.NA
    return out[["player_id", "player"]].dropna(subset=["player_id"]).drop_duplicates("player_id")

# ---------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------
def build_rb_rooms(opts: BuildOptions) -> pd.DataFrame:
    # 1) RB/FB pool from depth charts (preferred); loader handles roster fallback internally when needed
    rb_pool = load_depth_chart_rb_room(opts.season, week=opts.depth_chart_week)
    logger.info(f"rb_pool rows={len(rb_pool)} cols={list(rb_pool.columns)}")
    if opts.restrict_teams:
        allow = {t.upper() for t in opts.restrict_teams}
        rb_pool = rb_pool[rb_pool["team"].astype(str).str.upper().isin(allow)].copy()

    # 2) Previous-season data
    weekly_prev = load_weekly_offense(opts.prev_season)
    logger.info(f"weekly_prev rows={len(weekly_prev)}")
    snaps_prev = load_snap_counts(opts.prev_season)
    logger.info(f"snaps_prev rows={len(snaps_prev)}")

    # 3) Metrics (game-level -> seasonal summary)
    gmetrics = compute_player_game_metrics(weekly_prev[weekly_prev["season"] == opts.prev_season])
    smetrics = summarize_player_season(gmetrics, snaps_prev)
    logger.info(f"smetrics rows={len(smetrics)} cols={list(smetrics.columns)}")

    # 4) Previous team inference via snap counts
    # pick the team with the most offensive snaps last season for each player
    sc = snaps_prev.copy()
    # normalize likely column variants
    team_col = _flex_find(sc, "team", "recent_team", "team_abbr")
    pid_col  = _flex_find(sc, "player_id", "gsis_id")
    if not team_col or not pid_col:
        raise RuntimeError("Could not find team/player_id in snap counts frame.")
    sc = sc.rename(columns={team_col: "team", pid_col: "player_id"})
    prev_team = _pick_previous_team(snaps_prev)

    # 5) Rosters for age/college/pos sanity
    rost = load_rosters(opts.season)
    logger.info(f"rosters rows={len(rost)} cols={list(rost.columns)}")
    rost = _normalize_rosters(rost)

    # keep known-good columns if present
    want = [
        "player_id", "player", "pos", "age_2025", "college_name",
        "team", "player_name", "position",
        "birthdate", "age", "gsis_id", "espn_id", "pff_id",
    ]
    keep = [c for c in want if c in rost.columns]
    rost = rost[keep]

    # prefer a canonical 'team' column name
    if "team" not in rost.columns and "team_abbr" in rost.columns:
        rost = rost.rename(columns={"team_abbr": "team"})

    # Canonicalize roster columns for merge
    if "player_id" not in rost.columns and "gsis_id" in rost.columns:
        rost = rost.rename(columns={"gsis_id": "player_id"})
    if "player" not in rost.columns and "player_name" in rost.columns:
        rost = rost.rename(columns={"player_name": "player"})
    if "pos" not in rost.columns and "position" in rost.columns:
        rost = rost.rename(columns={"position": "pos"})

    # age as of Sept 1 of target season
    if "age_2025" not in rost.columns:
        if "birthdate" in rost.columns:
            rost["age_2025"] = rost["birthdate"].apply(lambda x: _age_on(x, date(opts.season, 9, 1)))
        elif "age" in rost.columns:
            rost["age_2025"] = pd.to_numeric(rost["age"], errors="coerce")
        else:
            rost["age_2025"] = pd.NA

    # 6) Base table: RB room + roster attributes (coalesce 'player' cleanly)
    _ro = rost.copy()
    keep = [c for c in ["player_id", "pos", "age_2025", "college_name", "player"] if c in _ro.columns]
    _ro = _ro[keep].copy()

    base = rb_pool.merge(_ro, on="player_id", how="left", suffixes=("", "_r"))

    # Coalesce to a single 'player' column
    if "player_r" in base.columns:
        if "player" not in base.columns:
            base["player"] = base["player_r"]
        else:
            base["player"] = base["player"].fillna(base["player_r"])
        base.drop(columns=["player_r"], inplace=True)
    for alt in ("player_x", "player_y", "player_name", "display_name"):
        if alt in base.columns:
            base["player"] = base.get("player").fillna(base[alt]) if "player" in base.columns else base[alt]
            base.drop(columns=[alt], inplace=True, errors="ignore")

    # Fill missing names from players table if possible
    need_name = base["player"].isna() if "player" in base.columns else pd.Series(False, index=base.index)
    if need_name.any():
        pmap = _players_name_map()
        if not pmap.empty:
            base = base.merge(pmap, on="player_id", how="left", suffixes=("", "_p"))
            base["player"] = base["player"].fillna(base["player_p"])
            base = base.drop(columns=[c for c in ["player_p"] if c in base.columns])

    # 7) Attach season metrics (try by ID first)
    out = base.merge(smetrics, on="player_id", how="left", suffixes=("", "_m"))

    # 7a) Fallback: fill where ID join failed, using player name if smetrics contains it
    if "snaps_2024" in out.columns:
        need_metrics = out["snaps_2024"].isna()
    else:
        # Create the column to drive the fallback filling
        out["snaps_2024"] = np.nan
        need_metrics = out["snaps_2024"].isna()

    if need_metrics.any() and "player" in smetrics.columns:
        alt = smetrics.dropna(subset=["player"]).drop_duplicates("player")
        cols_to_fill = [
            "snaps_2024","games_played","games_missed","touches_pg","targets_pg","catches_pg",
            "touch_share_pct","target_share_pct","rush_yds_pg","rec_yds_pg","tds_pg","fumbles_pg",
        ]
        out = out.merge(alt[["player"] + cols_to_fill], on="player", how="left", suffixes=("", "_byname"))
        for c in cols_to_fill:
            src = f"{c}_byname"
            if src in out.columns:
                out[c] = out[c].fillna(out[src])
                out.drop(columns=[src], inplace=True)

    # 8) Previous team: attach and also derive previous context (nfl/college)
    out = out.merge(prev_team, on="player_id", how="left")
    # If a player has no NFL prev team AND has a college name, treat as rookie (college prev)
    rookie_mask = out["previous_team"].isna() & out["college_name"].notna()
    out.loc[rookie_mask, "previous_team"] = out.loc[rookie_mask, "college_name"]
    out["previous_context"] = np.where(rookie_mask, "college", "nfl")

    # 9) Unit grades (OL & offense ranks), normalize team codes before merging
    unit = load_unit_grades_with_fallback(opts.unit_grades_override_csv)
    logger.info(f"unit rows={len(unit)} cols={list(unit.columns)} head={unit.head(3).to_dict(orient='records')}")
    out["team"]  = out["team"].apply(_norm_team_code)
    unit["team"] = unit["team"].apply(_norm_team_code)
    out = out.merge(unit, on="team", how="left")

    # 10) Dtypes & column ordering
    numeric_cols = [
        "snaps_2024","games_played","games_missed","touches_pg","targets_pg","catches_pg",
        "touch_share_pct","target_share_pct","rush_yds_pg","rec_yds_pg","tds_pg","fumbles_pg",
        "ol_rank","offense_rank",
    ]
    for c in numeric_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # Output columns in stable order
    cols_out = [
        "team","player_id","player","pos","age_2025",
        "previous_team","previous_context",
        "snaps_2024","games_played","games_missed","touches_pg","targets_pg","catches_pg",
        "touch_share_pct","target_share_pct","rush_yds_pg","rec_yds_pg","tds_pg","fumbles_pg",
        "ol_rank","offense_rank",
    ]
    # Ensure all requested columns exist
    for c in cols_out:
        if c not in out.columns:
            out[c] = np.nan

    return (
        out[cols_out]
        .sort_values(["team", "player"])
        .reset_index(drop=True)
    )
