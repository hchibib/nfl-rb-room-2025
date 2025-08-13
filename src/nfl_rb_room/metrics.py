from __future__ import annotations

import numpy as np
import pandas as pd


def _col(df: pd.DataFrame, *names: str) -> str:
    """Return the first column name that exists (case-insensitive)."""
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    raise KeyError(f"None of columns {names} found in df: {list(df.columns)[:10]}...")


def compute_player_game_metrics(weekly: pd.DataFrame) -> pd.DataFrame:
    """
    From weekly player stats (official-style), compute per-game touches, targets, receptions,
    yards, touchdowns, and fumbles. Output includes player_id, team, season, week, and player name
    (so we can join by name if snap counts lack player_id).
    """
    # keep regular season rows if column exists
    if "season_type" in weekly.columns:
        weekly = weekly[(weekly["season_type"].eq("REG")) | (weekly["season_type"].isna())].copy()

    # IDs and keys
    pid = _col(weekly, "player_id", "gsis_id")
    team_col = _col(weekly, "recent_team", "team")
    season_col = _col(weekly, "season")
    week_col = _col(weekly, "week")

    # include a player name for name-based joins later
    name_col = None
    for cand in ("player_display_name", "player_name", "player"):
        if cand in weekly.columns:
            name_col = cand
            break

    # stat columns (robust aliases)
    rush_att = None
    for cand in ("rushing_attempts", "rush_att", "rushing_att", "carries"):
        if cand in weekly.columns:
            rush_att = cand
            break
    if rush_att is None:
        raise KeyError("Could not find rushing attempts/carries column.")

    rec = _col(weekly, "receptions", "rec")
    targets = _col(weekly, "targets", "tgt")
    rush_yds = _col(weekly, "rushing_yards", "rush_yds")
    rec_yds = _col(weekly, "receiving_yards", "rec_yards", "rec_yds")
    rush_td = _col(weekly, "rushing_tds", "rush_tds", "rush_td")
    rec_td = _col(weekly, "receiving_tds", "rec_tds", "rec_td")

    # fumbles: prefer total if present, else sum components if available
    fumbles_cols = [c for c in ("fumbles", "fumbles_lost", "rushing_fumbles", "rushing_fumbles_lost", "receiving_fumbles")
                    if c in weekly.columns]

    keep = [pid, team_col, season_col, week_col]
    if name_col:
        keep.append(name_col)
    keep += [rush_att, rec, targets, rush_yds, rec_yds, rush_td, rec_td] + fumbles_cols

    w = weekly[keep].copy()
    rename_map = {
        pid: "player_id",
        team_col: "team",
        season_col: "season",
        week_col: "week",
        rush_att: "rush_att",
        rec: "rec",
        targets: "targets",
        rush_yds: "rush_yds",
        rec_yds: "rec_yds",
        rush_td: "rush_td",
        rec_td: "rec_td",
    }
    if name_col:
        rename_map[name_col] = "player"
    w = w.rename(columns=rename_map)

    # unified fumbles
    if "fumbles" in w.columns:
        w["fumbles_all"] = pd.to_numeric(w["fumbles"], errors="coerce")
    else:
        w["fumbles_all"] = 0
        for c in ("fumbles_lost", "rushing_fumbles", "rushing_fumbles_lost", "receiving_fumbles"):
            if c in w.columns:
                w["fumbles_all"] = w["fumbles_all"].fillna(0) + pd.to_numeric(w[c], errors="coerce").fillna(0)

    w["touches"] = w["rush_att"].fillna(0) + w["rec"].fillna(0)
    w["tds"] = w["rush_td"].fillna(0) + w["rec_td"].fillna(0)

    # Team totals by week
    team_week = w.groupby(["team", "season", "week"], as_index=False).agg(
        team_targets=("targets", "sum"),
        team_touches=("touches", "sum"),
    )

    out = w.merge(team_week, on=["team", "season", "week"], how="left")
    out["target_share"] = out["targets"] / out["team_targets"].replace(0, np.nan)
    out["touch_share"] = out["touches"] / out["team_touches"].replace(0, np.nan)

    # rename unified fumbles column to 'fumbles' for downstream code
    out = out.rename(columns={"fumbles_all": "fumbles"})
    # columns present now: player_id, team, season, week, (player?), rush_att, rec, targets, ... shares, fumbles
    return out


def summarize_player_season(game_df: pd.DataFrame, participation: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to per-player season metrics.
    - If snap counts have player_id: merge by ID (most reliable).
    - If snap counts are name-only: aggregate game stats by player name (+ team) and merge on that.
    Returns columns:
      player_id, player, snaps_2024, games_played, games_missed,
      touches_pg, targets_pg, catches_pg, touch_share_pct, target_share_pct,
      rush_yds_pg, rec_yds_pg, tds_pg, fumbles_pg
    """
    def _find(df, *names):
        d = {c.lower(): c for c in df.columns}
        for n in names:
            if n.lower() in d:
                return d[n.lower()]
        return None

    # ---- normalize participation (snap counts) ----
    pid_col  = _find(participation, "player_id", "gsis_id")
    name_col = _find(participation, "player", "player_name", "player_display_name")
    team_col = _find(participation, "recent_team", "team", "team_abbr")
    week_col = _find(participation, "week")
    off_snaps_col = _find(participation, "offense_snaps", "offense", "off_snaps", "o_snaps", "offense_pct")

    part = participation.copy()
    if pid_col: part = part.rename(columns={pid_col: "player_id"})
    if team_col and team_col != "team": part = part.rename(columns={team_col: "team"})
    if week_col and week_col != "week": part = part.rename(columns={week_col: "week"})
    if name_col and name_col != "player": part = part.rename(columns={name_col: "player"})

    part["offense_snaps"] = pd.to_numeric(part[off_snaps_col], errors="coerce") if off_snaps_col else np.nan
    part["active"] = part["offense_snaps"].fillna(0) > 0

    # ---- game stats aggregations ----
    # aggregate by ID (always)
    agg_id = game_df.groupby(["player_id"], as_index=False).agg(
        touches=("touches", "sum"),
        targets=("targets", "sum"),
        rec=("rec", "sum"),
        rush_yds=("rush_yds", "sum"),
        rec_yds=("rec_yds", "sum"),
        tds=("tds", "sum"),
        fumbles=("fumbles", "sum") if "fumbles" in game_df.columns else ("touches", "sum"),
        touch_share_mean=("touch_share", "mean"),
        target_share_mean=("target_share", "mean"),
    )

    # and aggregate by NAME (+ team) for environments without IDs in snap counts
    can_name_join = ("player" in game_df.columns)
    if can_name_join:
        key_name = ["player", "team"] if "team" in game_df.columns else ["player"]
        agg_name = game_df.groupby(key_name, as_index=False).agg(
            touches=("touches", "sum"),
            targets=("targets", "sum"),
            rec=("rec", "sum"),
            rush_yds=("rush_yds", "sum"),
            rec_yds=("rec_yds", "sum"),
            tds=("tds", "sum"),
            fumbles=("fumbles", "sum") if "fumbles" in game_df.columns else ("touches", "sum"),
            touch_share_mean=("touch_share", "mean"),
            target_share_mean=("target_share", "mean"),
        )
    else:
        agg_name = None

    # ---- participation aggregation ----
    if "player_id" in part.columns and part["player_id"].notna().any():
        key = ["player_id"]
        name_map = part[["player_id", "player"]].dropna().drop_duplicates()
        gp = part.groupby(key, as_index=False)["active"].sum().rename(columns={"active": "games_played"})
        snaps = part.groupby(key, as_index=False)["offense_snaps"].sum(min_count=1).rename(columns={"offense_snaps": "snaps_2024"})
        participation_agg = gp.merge(snaps, on=key, how="outer").merge(name_map, on=key, how="left")
        # merge game totals by ID
        out = participation_agg.merge(agg_id, on="player_id", how="left")
    elif "player" in part.columns:
        key = ["player", "team"] if "team" in part.columns else ["player"]
        gp = part.groupby(key, as_index=False)["active"].sum().rename(columns={"active": "games_played"})
        snaps = part.groupby(key, as_index=False)["offense_snaps"].sum(min_count=1).rename(columns={"offense_snaps": "snaps_2024"})
        participation_agg = gp.merge(snaps, on=key, how="outer")
        participation_agg["player_id"] = pd.NA
        # merge game totals by NAME (+ team)
        if agg_name is not None:
            out = participation_agg.merge(agg_name, on=key, how="left")
        else:
            out = participation_agg.copy()
            # ensure columns exist even if we couldn't name-join
            for c in ["touches","targets","rec","rush_yds","rec_yds","tds","fumbles","touch_share_mean","target_share_mean"]:
                out[c] = np.nan
    else:
        raise RuntimeError("snap counts missing both player_id and player name columns")

    # ---- per-game rates ----
    out["games_played"] = out["games_played"].fillna(0).astype(int)
    gp_nonzero = out["games_played"].replace(0, np.nan)

    def col_or_nan(df, name):
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(np.nan, index=df.index)

    for num, new in [
        ("touches", "touches_pg"),
        ("targets", "targets_pg"),
        ("rec", "catches_pg"),
        ("rush_yds", "rush_yds_pg"),
        ("rec_yds", "rec_yds_pg"),
        ("tds", "tds_pg"),
        ("fumbles", "fumbles_pg"),
    ]:
        vals = col_or_nan(out, num)
        out[new] = vals / gp_nonzero

    tsm = col_or_nan(out, "touch_share_mean")
    tgsm = col_or_nan(out, "target_share_mean")
    out["touch_share_pct"] = tsm * 100.0
    out["target_share_pct"] = tgsm * 100.0

    out["games_missed"] = (17 - out["games_played"]).clip(lower=0)

    keep_cols = ["player_id", "player", "snaps_2024", "games_played", "games_missed",
                 "touches_pg", "targets_pg", "catches_pg", "touch_share_pct",
                 "target_share_pct", "rush_yds_pg", "rec_yds_pg", "tds_pg", "fumbles_pg"]
    for c in keep_cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[keep_cols]
