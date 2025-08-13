from __future__ import annotations

import argparse
from pathlib import Path
from .pipeline import BuildOptions, build_rb_rooms


def main(argv=None):
    p = argparse.ArgumentParser(description="Build each 2025 NFL team's RB room with prior-season metrics.")
    p.add_argument("--season", type=int, default=2025, help="Roster season (default 2025)")
    p.add_argument("--prev", type=int, default=2024, help="Previous season for stats (default 2024)")
    p.add_argument("--teams", type=str, default=None, help="Comma-separated team codes to restrict (e.g., DAL,PHI)")
    p.add_argument("--dc-week", type=int, default=None, help="Depth chart week to pin (default: latest available)")
    p.add_argument("--outfile", type=str, default=None, help="Output file path (default: data/rb_rooms_<season>.csv/.parquet)")
    p.add_argument("--fmt", type=str, choices=["csv", "parquet"], default="csv", help="Output format")
    p.add_argument("--unit-grades-override", type=str, default=None, help="Optional CSV with columns: team,ol_rank,offense_rank")

    args = p.parse_args(argv)

    teams = [t.strip().upper() for t in args.teams.split(",")] if args.teams else None
    opts = BuildOptions(
        season=args.season,
        prev_season=args.prev,
        depth_chart_week=args.dc_week,
        restrict_teams=teams,
        unit_grades_override_csv=args.unit_grades_override,
    )

    df = build_rb_rooms(opts)

    outdir = Path("data")
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = args.outfile or str(outdir / f"rb_rooms_{args.season}.{args.fmt}")
    if args.fmt == "csv":
        df.to_csv(outfile, index=False)
    else:
        df.to_parquet(outfile, index=False)

    print(f"Wrote {outfile} with {len(df)} rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
