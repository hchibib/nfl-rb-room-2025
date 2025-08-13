from __future__ import annotations

import io
import os
from typing import Optional

import numpy as np
import pandas as pd
import pdfplumber
import requests
import nfl_data_py as nfl


_CANON_TEAM = {
    "JAX": "JAC", "WSH": "WAS", "ARZ": "ARI", "SD": "LAC", "STL": "LAR", "OAK": "LV", "LA": "LAR"
}
def _norm_team_code(x: str) -> str:
    x = str(x).strip().upper()
    return _CANON_TEAM.get(x, x)

def _validate_ranks_df(df: pd.DataFrame) -> pd.DataFrame:
    req = {"team", "ol_rank", "offense_rank"}
    missing = req - set(c.lower() for c in df.columns)
    if missing:
        raise ValueError(f"override CSV missing columns: {sorted(missing)}")

    # normalize columns & team codes
    colmap = {c.lower(): c for c in df.columns}
    out = pd.DataFrame({
        "team": df[colmap["team"]].astype(str).str.strip().str.upper().map(_norm_team_code),
        "ol_rank": pd.to_numeric(df[colmap["ol_rank"]], errors="coerce").astype("Int64"),
        "offense_rank": pd.to_numeric(df[colmap["offense_rank"]], errors="coerce").astype("Int64"),
    })

    # sanity checks
    teams = out["team"]
    if teams.nunique() != 32:
        raise ValueError(f"override CSV must have exactly 32 unique teams (found {teams.nunique()})")

    for col in ("ol_rank", "offense_rank"):
        if out[col].isna().any():
            bad = out.loc[out[col].isna(), "team"].tolist()
            raise ValueError(f"{col} has NaN/blank for teams: {bad}")
        # optional: enforce 1..32 range
        if not out[col].between(1, 32).all():
            bad = out.loc[~out[col].between(1,32), ["team", col]].values.tolist()
            raise ValueError(f"{col} out of range 1..32: {bad}")

    # duplicates?
    if out["team"].duplicated().any():
        dups = out[out["team"].duplicated()]["team"].tolist()
        raise ValueError(f"duplicate team rows in override: {dups}")

    return out



ESPN_CLAY_PDF_URL = "https://g.espncdn.com/s/ffldraftkit/25/NFLDK2025_CS_ClayProjections2025.pdf"




def load_depth_chart_rb_room(season: int, week: Optional[int] = None) -> pd.DataFrame:
    """
    Return RB/FB room using depth charts when available; otherwise fall back to
    seasonal rosters. Columns: team, player_id, player, pos, (optional) week
    """
    def _find(df, *names):
        d = {c.lower(): c for c in df.columns}
        for n in names:
            if n.lower() in d:
                return d[n.lower()]
        return None

    dc = nfl.import_depth_charts(years=[season])

    # Prefer depth charts if they have a usable position column
    pos_col = _find(dc, "position", "depth_chart_position", "position_group", "pos")
    team_col = _find(dc, "team", "recent_team", "team_abbr", "club_code")
    pid_col  = _find(dc, "gsis_id", "player_id", "nfl_gsis_id")
    name_col = _find(dc, "player", "player_name", "full_name")
    week_col = _find(dc, "week")

    if pos_col and team_col and pid_col:
        tmp = dc.copy()
        tmp["pos"] = tmp[pos_col].astype(str).str.upper()
        # Keep RB/FB; also catch weird tags like 'HB'/'TB'/'RB/FB'
        tmp = tmp[tmp["pos"].str.contains(r"\b(RB|FB|HB|TB)\b", na=False)]
        tmp = tmp.rename(columns={team_col: "team", pid_col: "player_id"})
        if name_col:
            tmp = tmp.rename(columns={name_col: "player"})
        else:
            tmp["player"] = pd.NA
        cols = ["team", "player_id", "player", "pos"]
        if week_col:
            tmp = tmp.rename(columns={week_col: "week"})
            cols.append("week")
        return tmp[cols].drop_duplicates()

    # ---- Fallback: seasonal rosters (no depth chart positions) ----
    r = nfl.import_seasonal_rosters([season])
    team_col = _find(r, "team", "recent_team", "team_abbr")
    pid_col  = _find(r, "player_id", "gsis_id")
    name_col = _find(r, "player_name", "player", "full_name")
    pos_col  = _find(r, "position", "pos")

    if not all([team_col, pid_col, pos_col]):
        raise RuntimeError("Could not locate team/player/position columns in rosters fallback.")

    rb = r.copy()
    rb["pos"] = rb[pos_col].astype(str).str.upper()
    rb = rb[rb["pos"].isin(["RB", "FB"])]

    rb = rb.rename(columns={team_col: "team", pid_col: "player_id"})
    if name_col:
        rb = rb.rename(columns={name_col: "player"})
    else:
        rb["player"] = pd.NA

    rb["week"] = pd.NA  # no week granularity in roster fallback
    return rb[["team", "player_id", "player", "pos", "week"]].drop_duplicates()


def load_weekly_offense(season: int) -> pd.DataFrame:
    """
    Weekly player stats with the exact columns we need (request explicitly).
    Falls back gracefully if some aliases differ.
    """
    # what columns exist in this version of the dataset?
    try:
        available = set(nfl.see_weekly_cols())
    except Exception:
        available = set(nfl.import_weekly_data([season]).columns)

    # meta we want if present
    meta = [c for c in ["player_id", "recent_team", "team", "season", "week",
                        "player_name", "player_display_name", "position", "position_group", "season_type"]
            if c in available]

    # stat aliases we’ll try to pull (we request whichever exist)
    aliases = {
        # some builds use "carries" for attempts
        "rushing_attempts": ["rushing_attempts", "rush_att", "rushing_att", "carries"],
        "rushing_yards":    ["rushing_yards", "rush_yds"],
        "rushing_tds":      ["rushing_tds", "rush_tds", "rush_td"],
        "receptions":       ["receptions", "rec"],
        "targets":          ["targets", "tgt"],
        "receiving_yards":  ["receiving_yards", "rec_yards", "rec_yds"],
        "receiving_tds":    ["receiving_tds", "rec_tds", "rec_td"],
        # split fumbles are common in some weekly schemas
        "fumbles":          ["fumbles", "fumbles_lost", "rushing_fumbles", "rushing_fumbles_lost", "receiving_fumbles"],
    }

    req = set(meta)
    for opts in aliases.values():
        req.update([c for c in opts if c in available])

    cols = sorted(req) if req else None
    return nfl.import_weekly_data([season], columns=cols, downcast=True)


def load_snap_counts(season: int) -> pd.DataFrame:
    """Per-game snap counts (PFR sourced)."""
    sc = nfl.import_snap_counts([season])
    return sc


def load_rosters(season: int) -> pd.DataFrame:
    """Seasonal rosters (birthdates, college, etc.)."""
    r = nfl.import_seasonal_rosters([season])
    return r


def load_draft_picks(season: int) -> pd.DataFrame:
    d = nfl.import_draft_picks([season])
    return d

def parse_mike_clay_unit_grades(pdf_url: str = ESPN_CLAY_PDF_URL) -> pd.DataFrame:
    """
    Parse ESPN Mike Clay's 2025 Unit Grades from the draft kit PDF.

    This version:
      • scans all pages,
      • detects teams whether listed in a normal column or transposed into headers,
      • accepts letter grades (A+, A, …, F) or numeric values,
      • aggregates rows from many small tables (e.g., per-division) into one union,
      • ranks OL and Offense over the union,
      • writes debug candidates to data/_debug_tables/candidates.csv when helpful.
    """
    import os, io, re, numpy as np, pandas as pd, pdfplumber, requests
    import nfl_data_py as nfl

    resp = requests.get(pdf_url, timeout=60)
    resp.raise_for_status()
    buf = io.BytesIO(resp.content)

    # Team mappings
    teams = nfl.import_team_desc()[["team_name", "team_abbr"]].drop_duplicates()
    name_to_abbr = {str(n).strip().upper(): str(a).strip().upper() for n, a in teams.values}
    abbr_set = set(teams.team_abbr.astype(str).str.upper())

    def to_abbr_cell(v):
        s = str(v or "").strip()
        if not s:
            return None
        u = s.upper()
        if u in abbr_set:
            return u
        return name_to_abbr.get(u)

    # Letter grades -> numeric score (higher is better). Numbers pass through.
    order = ["A+","A","A-","B+","B","B-","C+","C","C-","D+","D","D-","F"]
    idx   = {g: len(order)-i for i, g in enumerate(order)}
    def to_score(x):
        s = str(x or "").strip().upper().replace("–","-").replace("—","-")
        if s in idx:
            return float(idx[s])
        try:
            return float(s)
        except Exception:
            return np.nan

    def has_token(s: str, patterns: list[str]) -> bool:
        t = (s or "").upper()
        return any(re.search(p, t) for p in patterns)

    # headers we consider for OL and Offense
    OL_PATTERNS   = [r"\bOL\b", r"OFFENSIVE\s*LINE", r"\bO[-\s]?LINE\b"]
    OFF_PATTERNS  = [r"\bOFFENSE\b", r"\bOFF\b", r"OVERALL\s*OFFENSE"]  # avoid 'FRONT OFFICE'
    FRONT_OFFICE  = r"FRONT\s*OFFICE"

    os.makedirs("data/_debug_tables", exist_ok=True)
    cand_rows = []  # collect all candidates (team, ol_score, off_score, page, table, ol_col, off_col)

    with pdfplumber.open(buf) as pdf:
        # Prefer pages that mention UNIT GRADES; fallback to all
        target_pages = []
        for i, p in enumerate(pdf.pages):
            t = (p.extract_text() or "").upper()
            if "UNIT GRADE" in t or "UNIT GRADES" in t:
                target_pages.append(i)
        if not target_pages:
            target_pages = list(range(len(pdf.pages)))

        for pidx in target_pages:
            page = pdf.pages[pidx]
            tables = page.extract_tables() or []
            for tidx, rows in enumerate(tables):
                if not rows or len(rows) < 4:
                    continue

                # Normalize ragged rows -> rectangle
                maxlen = max(len(r or []) for r in rows)
                norm = [list(r or []) + [""] * (maxlen - len(r or [])) for r in rows]
                header, data = norm[0], norm[1:]
                df = pd.DataFrame(data, columns=[(c or "").strip() for c in header])

                # Try 1: team names in a column
                team_col, hits = None, -1
                for c in df.columns:
                    h = sum(to_abbr_cell(v) is not None for v in df[c])
                    if h > hits:
                        team_col, hits = c, h

                mode = "col" if hits >= 4 else None

                # Try 2: teams across header (transposed layout)
                if mode is None:
                    hdr_hits = {j: (to_abbr_cell(df.columns[j]) is not None) for j in range(len(df.columns))}
                    if sum(hdr_hits.values()) >= 4:
                        dfT = pd.DataFrame(df.values.T)
                        dfT.columns = [f"c{i}" for i in range(len(dfT.columns))]
                        dfT.insert(0, "TEAM", list(df.columns))
                        df = dfT
                        team_col = "TEAM"
                        mode = "hdr"

                if mode is None:
                    continue  # not a relevant table

                # Identify score-like columns
                score_cols = []
                for c in df.columns:
                    if c == team_col:
                        continue
                    vals = pd.Series(df[c]).map(to_score)
                    if vals.notna().sum() >= 4:
                        score_cols.append(c)
                if not score_cols:
                    continue

                # Choose OL column
                ol_col = None
                for c in score_cols:
                    if has_token(c, OL_PATTERNS):
                        ol_col = c
                        break
                if ol_col is None:
                    # fallback: first score-like column that is NOT offense/front office
                    for c in score_cols:
                        if not has_token(c, OFF_PATTERNS) and not has_token(c, [FRONT_OFFICE]):
                            ol_col = c
                            break
                if ol_col is None:
                    continue

                # Choose Offense column (if it exists)
                off_col = None
                for c in score_cols:
                    if has_token(c, OFF_PATTERNS) and not has_token(c, [FRONT_OFFICE]):
                        off_col = c
                        break

                out = pd.DataFrame({
                    "team": pd.Series(df[team_col]).map(to_abbr_cell),
                    "ol_score": pd.Series(df[ol_col]).map(to_score),
                    "off_score": pd.Series(df[off_col]).map(to_score) if off_col else np.nan,
                }).dropna(subset=["team"])

                if out["ol_score"].notna().sum() >= 2:  # very permissive; we union later
                    out["__page"] = pidx + 1
                    out["__table"] = tidx
                    out["__ol_col"] = ol_col
                    out["__off_col"] = off_col if off_col else ""
                    cand_rows.append(out)

    if not cand_rows:
        raise RuntimeError("Could not parse ESPN Unit Grades table from the PDF")

    # Union candidates, keeping the BEST available scores per team
    uni = pd.concat(cand_rows, ignore_index=True)
    # optional: write debug
    try:
        uni.to_csv("data/_debug_tables/candidates.csv", index=False)
    except Exception:
        pass

    # keep the max score per team (scores are ordinal; duplicates collapse fine)
    agg = (uni.groupby("team", as_index=False)
              .agg(ol_score=("ol_score", "max"),
                   off_score=("off_score", "max")))

    n_teams = agg["team"].nunique()
    if n_teams < 28 or agg["ol_score"].notna().sum() < 28:
        raise RuntimeError(f"Parsed too few teams from Unit Grades (got {n_teams}). See data/_debug_tables/candidates.csv")

    # Rank
    agg["ol_rank"] = agg["ol_score"].rank(method="min", ascending=False).astype("Int64")
    if agg["off_score"].notna().sum() >= 20:
        agg["offense_rank"] = agg["off_score"].rank(method="min", ascending=False).astype("Int64")
    else:
        agg["offense_rank"] = pd.Series([pd.NA] * len(agg), dtype="Int64")

    return agg[["team", "ol_rank", "offense_rank"]]

def load_unit_grades_with_fallback(override_csv: str | None) -> pd.DataFrame:
    """
    Load team-level unit grades/ranks (OL + overall offense).

    Priority:
      1) If an override CSV is provided, use it (validate strictly).
         - Prefer numeric ranks: team, ol_rank, offense_rank
         - Or compute ranks from grades: team, ol_grade[, offense_grade]
      2) Else, try ESPN/Mike Clay PDF parser.
         - Accept ranks directly if present, or compute ranks from grade columns.

    Returns: DataFrame with columns ['team','ol_rank','offense_rank'].
    Raises a clear error if neither override nor PDF yields valid data.
    """
    import pandas as pd, numpy as np

    # --------------------- Helpers (local) ---------------------

    # Canonical team codes to avoid join mismatches
    _CANON_TEAM = {
        "JAX": "JAC", "WSH": "WAS", "ARZ": "ARI", "SD": "LAC",
        "STL": "LAR", "OAK": "LV", "LA": "LAR",
    }
    def _norm_team_code(x) -> str:
        s = str(x).strip().upper()
        return _CANON_TEAM.get(s, s)

    # Grade → numeric score (letters or numbers accepted)
    ORDER = ["A+","A","A-","B+","B","B-","C+","C","C-","D+","D","D-","F"]
    IDX = {g: len(ORDER) - i for i, g in enumerate(ORDER)}
    def _to_score(val):
        s = str(val or "").strip().upper().replace("–", "-").replace("—", "-")
        if s in IDX:
            return float(IDX[s])
        try:
            return float(s)
        except Exception:
            return np.nan

    def _finalize_and_validate(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize, coerce, and enforce invariants."""
        out = df.copy()
        out["team"] = out["team"].astype(str).map(_norm_team_code)
        out["ol_rank"] = pd.to_numeric(out["ol_rank"], errors="coerce").astype("Int64")
        out["offense_rank"] = pd.to_numeric(out["offense_rank"], errors="coerce").astype("Int64")

        if out["team"].nunique() != 32:
            raise ValueError(f"override must cover exactly 32 unique teams (found {out['team'].nunique()})")
        if out["team"].duplicated().any():
            dups = out.loc[out["team"].duplicated(), "team"].tolist()
            raise ValueError(f"duplicate team rows: {dups}")

        for col in ("ol_rank", "offense_rank"):
            if out[col].isna().any():
                missing = out.loc[out[col].isna(), "team"].tolist()
                raise ValueError(f"{col} has NaN/blank for teams: {missing}")
            if not out[col].between(1, 32).all():
                bad = out.loc[~out[col].between(1, 32), ["team", col]].values.tolist()
                raise ValueError(f"{col} must be in 1..32 (bad rows: {bad})")

        return out[["team", "ol_rank", "offense_rank"]]

    def _from_ranks(raw: pd.DataFrame, cols: dict) -> pd.DataFrame:
        tmp = pd.DataFrame({
            "team": raw[cols["team"]],
            "ol_rank": raw[cols["ol_rank"]],
            "offense_rank": raw[cols["offense_rank"]],
        })
        return _finalize_and_validate(tmp)

    def _from_grades(raw: pd.DataFrame, cols: dict) -> pd.DataFrame:
        ol_key  = next((k for k in ("ol_grade", "ol", "oline", "offensive_line") if k in cols), None)
        off_key = next((k for k in ("offense_grade", "off_grade", "overall", "offense") if k in cols), None)
        if not ol_key:
            raise ValueError("No 'ol_rank' and no OL grade column (try 'ol_grade').")

        ol_scores  = raw[cols[ol_key]].map(_to_score)
        off_scores = raw[cols[off_key]].map(_to_score) if off_key else pd.Series([np.nan] * len(raw))

        out = pd.DataFrame({
            "team": raw[cols["team"]],
            "ol_rank": ol_scores.rank(method="min", ascending=False),
            "offense_rank": off_scores.rank(method="min", ascending=False) if off_scores.notna().sum() >= 20 else np.nan,
        })
        return _finalize_and_validate(out)

    def _read_override(path: str) -> pd.DataFrame:
        df = pd.read_csv(path, dtype=str).fillna("")
        cols = {c.lower(): c for c in df.columns}
        if "team" not in cols:
            raise ValueError("override CSV must include a 'team' column")

        has_ranks = "ol_rank" in cols and "offense_rank" in cols
        if has_ranks:
            tmp_ol = pd.to_numeric(df[cols["ol_rank"]], errors="coerce")
            tmp_of = pd.to_numeric(df[cols["offense_rank"]], errors="coerce")
            if tmp_ol.notna().sum() == 0 and tmp_of.notna().sum() == 0:
                # ranks provided but blank ⇒ attempt grades
                return _from_grades(df, cols)
            return _from_ranks(df, cols)

        # no ranks ⇒ require grades
        return _from_grades(df, cols)

    # ------------------------- Main logic -------------------------

    if override_csv:
        try:
            return _read_override(override_csv)
        except Exception as e:
            print(f"[unit_grades] override CSV read failed ({e}); attempting ESPN PDF fallback...")

    try:
        pdf_df = parse_mike_clay_unit_grades()  # existing func in this module
        cols = {c.lower(): c for c in pdf_df.columns}
        if {"team", "ol_rank", "offense_rank"}.issubset(cols):
            tmp = pdf_df.rename(columns={
                cols["team"]: "team",
                cols["ol_rank"]: "ol_rank",
                cols["offense_rank"]: "offense_rank",
            })
            return _finalize_and_validate(tmp)
        return _from_grades(pdf_df, cols)

    except Exception as e:
        raise RuntimeError(
            "Could not obtain unit grades from override CSV or ESPN PDF. "
            "Provide a filled 'data/unit_grades_override_ranks.csv' with "
            "team,ol_rank,offense_rank (1..32) OR a grades CSV "
            "(team, ol_grade[, offense_grade]). "
            f"Original error: {e}"
        )
